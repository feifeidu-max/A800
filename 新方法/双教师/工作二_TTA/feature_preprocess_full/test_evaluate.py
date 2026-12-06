#!/usr/bin/env python3
"""Synthetic-only tests; run with Python isolated mode."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('full_evaluator_under_test', HERE / 'evaluate.py')
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
REF_PATH = HERE.parent / 'norm_entropy' / 'evaluate.py'
if not REF_PATH.exists():
    REF_PATH = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_norm_entropy_20261107/code_evaluate_v1/evaluate.py')
REF = E.load_reference(REF_PATH)


def write(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False), encoding='utf-8')


def fake_run(root, seed, plan, inputs):
    root.mkdir()
    identity = dict(inputs=inputs, inference_seed=seed, source_model_state_sha256=E.MODEL_SHA,
                    source_model_saw_support=True, support_point_labels_read=False,
                    support_registration_metadata_read=True, query_labels_read=False,
                    shared_source_extraction_for_all_branches=True, historical_validation_exposure=True,
                    blind_test=False, training_test_rng_bitwise_reproduced=False, physical_gpu=1,
                    source_model_forward_executed=True)
    write(root / 'input_identity.json', identity)
    write(root / 'runtime.json', dict(source_model_forward_executed=True))
    costs = []
    records = []
    for row in plan['scenes']:
        scene, n = row['scene'], row['points']
        ids = np.arange(n, dtype=np.int64)
        pred = np.zeros((6, n), dtype=np.uint8)
        pred[2:, 0] = 1
        prob = np.eye(57, dtype=np.float32)[pred]
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        np.savez(root / paths['prediction'], scene=np.asarray(scene), point_id=ids, pred=pred,
                 branches=np.asarray(E.BRANCHES))
        np.savez(root / paths['sample'], scene=np.asarray(scene), point_id=ids, prob=prob,
                 branches=np.asarray(E.BRANCHES))
        actual_seed = int(hashlib.sha256(json.dumps([seed, 'val', scene], ensure_ascii=False, sort_keys=True,
                          separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()[:8], 16)
        adapter = dict(query_labels_read=False, source_model_forward_executed=False, source_model_update_count=0,
                       model_parameters_unchanged=True, source_zero_exact=True, source_zero_argmax_equal=True,
                       point_id_is_raw_row=True, invalid_feature_count=1, invalid_feature_rows=[1],
                       invalid_rows_by_variant=dict(raw=[1], l2=[1, 2], cl2=[1]),
                       cpu_gpu_score_max_abs=dict(raw=0., l2=0., cl2=0.),
                       selected_branch='cl2_linear', selected_exact=True)
        hashes = {b: hashlib.sha256(prob[i].tobytes()).hexdigest() for i, b in enumerate(E.BRANCHES)}
        checks = dict(adapter_checks=adapter, source_extraction=dict(query_gt_loaded=False, same_forward=True,
                      point_id_is_raw_row=True, raw_points=n, amp=False, scene_seed=actual_seed,
                      min_point_visits=1, max_point_visits=2, original_mapping='identity'),
                      probability_sha256=hashes, probability_hash_format=dict(algorithm='sha256', dtype='float32',
                      byte_order='little', order='C', shape=[n, 57]),
                      geometry_sha256={k: row['geometry'][k]['sha256'] for k in ('coord', 'color', 'normal')},
                      full_probability_saved=False, source_model_forward_executed=True, query_labels_read=False)
        write(root / paths['checks'], checks)
        records.append(dict(scene=scene, points=n, paths=paths, invalid_feature_count=1,
                            sha256={k: E.sha(root / p) for k, p in paths.items()}))
        costs.append(dict(scene=scene, source_forward_fragment_calls=1, source_model_state_before=E.MODEL_SHA,
                          source_model_state_after=E.MODEL_SHA, extractor_timings=dict(fragments=1)))
    write(root / 'cost.json', dict(source_model_forward_executed=True, query_labels_read=False,
          source_model_update_count=0, fit_count=0, temperature_fit_count=0, scenes=costs,
          source_forward_attempted=len(costs), source_forward_fragment_calls=len(costs)))
    files = {p.name: E.sha(p) for p in root.iterdir()}
    seal = dict(schema_version=1, status='sealed', stage='full', seed=seed, inputs=inputs,
                branches=list(E.BRANCHES), scenes=[r['scene'] for r in plan['scenes']], scene_predictions=records,
                files=files, selection_seal=E.SELECTION_SHA, query_labels_read=False,
                evaluation_performed=False, formal_eligible=False, no_full_probability_saved=True)
    write(root / 'prediction_seal.json', seal)
    return E.sha(root / 'prediction_seal.json')


class SyntheticTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.patch = mock.patch.object(E, 'SCENE_COUNT', 2)
        self.patch.start(); self.addCleanup(self.patch.stop)
        self.plan = dict(data_root='synthetic', scenes=[dict(scene='scene0001_00', points=3,
            geometry={k: dict(sha256='1' * 64) for k in ('coord', 'color', 'normal')}),
            dict(scene='scene0002_00', points=3, geometry={k: dict(sha256='2' * 64)
                 for k in ('coord', 'color', 'normal')})])
        self.selection = dict(winner=dict(variant='cl2', alpha=.4),
                              variants={v: dict(alpha=.4) for v in E.VARIANTS})
        self.sel_dir = self.root / 'selection'; self.sel_dir.mkdir()
        write(self.sel_dir / 'item.json', {})
        self.sel_seal = dict(files={'item.json': E.sha(self.sel_dir / 'item.json')}, inputs={'synthetic': 'identity'})
        write(self.sel_dir / 'selection_seal.json', self.sel_seal)
        self.inputs = E.prediction_inputs(REF, '3' * 64, self.sel_seal)
        self.first = self.root / 'first'; self.second = self.root / 'second'
        self.first_sha = fake_run(self.first, E.SEEDS[0], self.plan, self.inputs)
        self.second_sha = fake_run(self.second, E.SEEDS[1], self.plan, self.inputs)

    def test_real_plan_and_protocol_hashes(self):
        protocol = HERE.parent / '固定特征预处理_完整312双推理种子验证协议_20261108.md'
        if not protocol.exists():
            protocol = HERE.parent / 'protocol_v1.md'
        self.assertEqual(E.sha(protocol), E.PROTOCOL_SHA)
        path = HERE.parent / '实验记录' / '20261108_score_full' / 'scene_plan.json'
        if not path.exists():
            path = HERE.parent / 'plans_v1' / 'scene_plan.json'
        self.assertEqual(E.sha(path), E.PLAN_SHA)

    def verify(self, root, digest, seed):
        with mock.patch.object(E, 'SELECTION_SHA', E.SELECTION_SHA):
            return E.verify_prediction_seal(REF, root, digest, self.plan, self.inputs, seed)

    def test_seeds_and_axes_rejected(self):
        with self.assertRaises(ValueError):
            self.verify(self.first, self.first_sha, E.SEEDS[1])
        seal = self.verify(self.first, self.first_sha, E.SEEDS[0])
        path = self.first / seal['scene_predictions'][0]['paths']['prediction']
        with np.load(path, allow_pickle=False) as src:
            data = {k: src[k] for k in src.files}
        data['point_id'] = np.array([1, 0, 2], dtype=np.int64)
        np.savez(path, **data)
        with self.assertRaises(ValueError):
            E.load_predictions(REF, self.first, seal, self.plan, self.inputs, E.SEEDS[0], self.selection)

    def test_selected_and_invalid_fallback(self):
        seal = self.verify(self.first, self.first_sha, E.SEEDS[0])
        E.load_predictions(REF, self.first, seal, self.plan, self.inputs, E.SEEDS[0], self.selection)
        path = self.first / seal['scene_predictions'][0]['paths']['checks']
        checks = REF.read_json(path)
        checks['adapter_checks']['selected_exact'] = False
        write(path, checks)
        with self.assertRaises(ValueError):
            E.load_predictions(REF, self.first, seal, self.plan, self.inputs, E.SEEDS[0], self.selection)
        checks['adapter_checks']['selected_exact'] = True
        checks['adapter_checks']['invalid_rows_by_variant']['l2'].append(0)
        write(path, checks)
        with self.assertRaises(ValueError):
            E.load_predictions(REF, self.first, seal, self.plan, self.inputs, E.SEEDS[0], self.selection)

    def test_two_runs_evaluation_reads_each_target_once(self):
        runs = []
        for root, digest, seed in ((self.first, self.first_sha, E.SEEDS[0]),
                                   (self.second, self.second_sha, E.SEEDS[1])):
            seal = self.verify(root, digest, seed)
            runs.append(E.load_predictions(REF, root, seal, self.plan, self.inputs, seed, self.selection)[0])
        calls = []
        def target(root, scene, ids):
            calls.append(scene)
            return np.array([1, 0, -1], dtype=np.int64), {}
        with mock.patch.object(REF, 'read_target', side_effect=target):
            result, scene_cm, total = E.evaluate(REF, self.plan, runs, lambda: None)
        self.assertEqual(calls, [r['scene'] for r in self.plan['scenes']])
        self.assertEqual(scene_cm.shape, (2, 2, 6, 57, 57))
        self.assertEqual(total.shape, (2, 6, 57, 57))
        transition = REF.transition(runs[0][0][1][5], runs[0][0][1][0], np.array([1, 0, -1]))
        self.assertEqual(result['by_seed']['20261106']['aggregate']['support_selected']['comparisons']
                         ['vs_source']['transition'], {k: 2 * v for k, v in transition.items()})
        self.assertGreater(result['mean_delta_pp_vs_source']['support_selected']['accuracy'], 0)
        self.assertFalse(result['base_hard_veto'])

    def test_recheck_after_load_before_target(self):
        worker = self.root / 'worker'; worker.write_bytes(b'worker')
        protocol = self.root / 'protocol'; protocol.write_bytes(b'protocol')
        planfile = self.root / 'plan'; planfile.write_bytes(b'plan')
        out = self.root / 'out'; out.mkdir()
        args = SimpleNamespace(plan=planfile, protocol=protocol, prediction_worker=worker,
            prediction_worker_sha256=E.sha(worker), reference_evaluator=REF_PATH, worker_sha256=E.sha(E.__file__),
            selection_dir=self.sel_dir, first_dir=self.first, second_dir=self.second,
            first_seal_sha256=self.first_sha, second_seal_sha256=self.second_sha)
        original = E.load_predictions
        def load_then_corrupt(ref, root, *values):
            loaded = original(ref, root, *values)
            if Path(root) == self.second:
                (self.first / 'runtime.json').write_bytes(b'changed after loading')
            return loaded
        with mock.patch.object(E, 'PLAN_SHA', E.sha(planfile)), mock.patch.object(E, 'PROTOCOL_SHA', E.sha(protocol)), \
             mock.patch.object(E, 'SELECTION_SHA', E.sha(self.sel_dir / 'selection_seal.json')), \
             mock.patch.object(E, 'validate_plan', return_value=self.plan), \
             mock.patch.object(E, 'verify_selection', return_value=(self.sel_seal, self.selection)), \
             mock.patch.object(E, 'prediction_inputs', return_value=self.inputs), \
             mock.patch.object(E, 'load_predictions', side_effect=load_then_corrupt), \
             mock.patch.object(REF, 'read_target', side_effect=AssertionError('target opened too early')):
            args.first_seal_sha256 = fake_reseal(self.first, self.inputs, E.SELECTION_SHA)
            args.second_seal_sha256 = fake_reseal(self.second, self.inputs, E.SELECTION_SHA)
            with self.assertRaises(ValueError):
                E.run(args, out, REF, [False])

    def test_both_seals_before_loading_and_reading(self):
        worker = self.root / 'worker'; worker.write_bytes(b'worker')
        protocol = self.root / 'protocol'; protocol.write_bytes(b'protocol')
        planfile = self.root / 'plan'; planfile.write_bytes(b'plan')
        out = self.root / 'out'; out.mkdir()
        args = SimpleNamespace(plan=planfile, protocol=protocol, prediction_worker=worker,
            prediction_worker_sha256=E.sha(worker), reference_evaluator=REF_PATH, worker_sha256=E.sha(E.__file__),
            selection_dir=self.sel_dir, first_dir=self.first, second_dir=self.second,
            first_seal_sha256=self.first_sha, second_seal_sha256=self.second_sha)
        # Bind the synthetic worker to both prediction identities.
        self.inputs['worker'] = args.prediction_worker_sha256
        self.first_sha = fake_reseal(self.first, self.inputs)
        self.second_sha = fake_reseal(self.second, self.inputs)
        args.first_seal_sha256, args.second_seal_sha256 = self.first_sha, self.second_sha
        member = self.second / 'runtime.json'; member.write_bytes(b'corrupted')
        with mock.patch.object(E, 'PLAN_SHA', E.sha(planfile)), mock.patch.object(E, 'PROTOCOL_SHA', E.sha(protocol)), \
             mock.patch.object(E, 'SELECTION_SHA', E.sha(self.sel_dir / 'selection_seal.json')), \
             mock.patch.object(E, 'validate_plan', return_value=self.plan), \
             mock.patch.object(E, 'verify_selection', return_value=(self.sel_seal, self.selection)), \
             mock.patch.object(E, 'prediction_inputs', return_value=self.inputs), \
             mock.patch.object(E.np, 'load', side_effect=AssertionError('prediction opened too early')), \
             mock.patch.object(REF, 'read_target', side_effect=AssertionError('target opened too early')):
            # Selection seal is fixed in prediction seals, so retain its original value for this gate.
            args.first_seal_sha256 = fake_reseal(self.first, self.inputs, E.SELECTION_SHA)
            args.second_seal_sha256 = fake_reseal(self.second, self.inputs, E.SELECTION_SHA, preserve_files=True)
            with self.assertRaises(ValueError):
                E.run(args, out, REF, [False])


def fake_reseal(root, inputs, selection_sha=None, preserve_files=False):
    path = root / 'prediction_seal.json'
    seal = REF.read_json(path)
    seal['inputs'] = inputs
    if selection_sha is not None:
        seal['selection_seal'] = selection_sha
    identity = REF.read_json(root / 'input_identity.json'); identity['inputs'] = inputs
    write(root / 'input_identity.json', identity)
    seal['files']['input_identity.json'] = E.sha(root / 'input_identity.json')
    if not preserve_files:
        seal['files']['runtime.json'] = E.sha(root / 'runtime.json')
    write(path, seal)
    return E.sha(path)


if __name__ == '__main__':
    unittest.main()
