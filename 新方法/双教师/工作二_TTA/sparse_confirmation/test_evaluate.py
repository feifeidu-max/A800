"""Synthetic, label-free integration tests for the confirmation evaluator."""
import contextlib
import importlib.util
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = ROOT / 'practical_adaptation' / 'evaluate_val.py'
PLAN = ROOT / '实验记录' / '20261107_sparse_confirmation' / 'scene_plan.json'
SPEC = importlib.util.spec_from_file_location('_confirmation_evaluator_test', HERE / 'evaluate.py')
EVALUATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVALUATOR)


def write_json(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')


def fixture(root):
    prediction_dir = root / 'predictions'
    prediction_dir.mkdir()
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    ids = np.arange(5, dtype=np.int64)
    pred = np.asarray([[0, 12, 0, 12, 4], [0, 0, 0, 13, 4], [0, 0, 12, 13, 4]], dtype=np.uint8)
    files, records = {}, []
    for row in plan['scenes']:
        scene = row['scene']
        name = 'predictions_' + scene + '.npz'
        np.savez(prediction_dir / name, scene=np.asarray(scene), point_id=ids, pred=pred,
                 branches=np.asarray(EVALUATOR.BRANCHES))
        files[name] = EVALUATOR.sha(prediction_dir / name)
        records.append(dict(scene=scene, n_points=len(ids), path=name, sha256=files[name]))
    auxiliary = prediction_dir / 'checks.json'
    write_json(auxiliary, {'synthetic': True})
    files[auxiliary.name] = EVALUATOR.sha(auxiliary)
    seal = prediction_dir / 'prediction_seal.json'
    write_json(seal, dict(schema_version=1, status='sealed', branches=list(EVALUATOR.BRANCHES),
                          inputs={'scene_plan': EVALUATOR.PLAN_SHA}, files=files,
                          scene_predictions=records, query_labels_read=False))
    write_json(prediction_dir / 'summary.json', dict(completed=True, scene_count=24, fit_count=0,
               query_labels_read=False, prediction_seal_sha256=EVALUATOR.sha(seal)))
    protocol = root / 'protocol.md'
    protocol.write_text('synthetic protocol', encoding='utf-8')
    extractor_path = root / 'extractor.py'
    extractor_path.write_text('# synthetic; never imported', encoding='utf-8')
    extractor = SimpleNamespace(CLASS_NAMES=tuple('class_%d' % i for i in range(57)),
                                RAW_CLASS_IDS=tuple(range(57)))
    return SimpleNamespace(prediction_dir=prediction_dir, seal=seal, files=files, records=records,
                           protocol=protocol, extractor_path=extractor_path, extractor=extractor,
                           data_root='/datasets/public/ScanNet200')


def argv(data, out):
    return ['--prediction-dir', str(data.prediction_dir), '--prediction-seal-sha256', EVALUATOR.sha(data.seal),
            '--scene-plan', str(PLAN), '--scene-plan-sha256', EVALUATOR.PLAN_SHA,
            '--data-root', data.data_root, '--extractor', str(data.extractor_path),
            '--extractor-sha256', EVALUATOR.sha(data.extractor_path),
            '--protocol', str(data.protocol), '--protocol-sha256', EVALUATOR.sha(data.protocol),
            '--worker-sha256', EVALUATOR.sha(EVALUATOR.__file__), '--out-dir', str(out),
            '--reference-evaluator', str(REFERENCE), '--reference-evaluator-sha256', EVALUATOR.REFERENCE_SHA]


def target(root, scene, ids, extractor):
    return np.asarray([0, 0, 12, 12, -1], dtype=np.int32), {'synthetic': scene}


class ConfirmationEvaluatorTests(unittest.TestCase):
    def reference(self):
        return EVALUATOR.load_reference(REFERENCE, EVALUATOR.REFERENCE_SHA)

    def test_fixed_plan_reference_and_tuple_bindings(self):
        self.assertEqual(EVALUATOR.sha(REFERENCE), EVALUATOR.REFERENCE_SHA)
        self.assertEqual(EVALUATOR.sha(PLAN), EVALUATOR.PLAN_SHA)
        ref = self.reference()
        plan = EVALUATOR.bind_plan(PLAN, EVALUATOR.PLAN_SHA, '/datasets/public/ScanNet200', ref)
        self.assertIsInstance(ref.SCENES, tuple)
        self.assertIsInstance(ref.BRANCHES, tuple)
        self.assertEqual(ref.BRANCHES, ('source', 'source__l2_t1', 'source__l2_t10'))
        self.assertEqual(ref.SCENES, tuple(row['scene'] for row in plan['scenes']))
        self.assertEqual(ref.PLAN_SHA, EVALUATOR.PLAN_SHA)
        self.assertEqual([len(plan['excluded_' + key + '_rooms']) for key in ('support', 'locked', 'selection')],
                         [191, 7, 12])
        self.assertEqual(len(ref.SCENES), 24)
        with self.assertRaisesRegex(ValueError, 'reference evaluator SHA'):
            EVALUATOR.load_reference(REFERENCE, '0' * 64)
        with self.assertRaisesRegex(ValueError, 'confirmation plan SHA'):
            EVALUATOR.bind_plan(PLAN, '0' * 64, '/datasets/public/ScanNet200', ref)
        with tempfile.TemporaryDirectory() as folder:
            altered = Path(folder) / 'plan.json'
            selected = plan['excluded_selection_rooms'][0]
            plan['scenes'][0].update(scene=selected + '_00', physical_room=selected)
            write_json(altered, plan)
            with self.assertRaisesRegex(ValueError, 'confirmation plan SHA'):
                EVALUATOR.bind_plan(altered, EVALUATOR.PLAN_SHA, '/datasets/public/ScanNet200', ref)
            with mock.patch.object(EVALUATOR, 'PLAN_SHA', EVALUATOR.sha(altered)):
                with self.assertRaisesRegex(ValueError, 'overlap exclusions'):
                    EVALUATOR.bind_plan(altered, EVALUATOR.PLAN_SHA, '/datasets/public/ScanNet200', ref)

    def test_cli_and_comparison_indices(self):
        actions = [action for action in EVALUATOR.parser()._actions if action.required]
        self.assertEqual(len(actions), 13)
        self.assertEqual(EVALUATOR.comparison_indices(0), {'versus_source': 0})
        self.assertEqual(EVALUATOR.comparison_indices(1), {'versus_source': 0})
        self.assertEqual(EVALUATOR.comparison_indices(2), {'versus_source': 0, 'versus_one_hop_same_lambda': 1})
        for invalid in (-1, 3, True):
            with self.assertRaises(ValueError):
                EVALUATOR.comparison_indices(invalid)

    def test_full_run_verifies_every_file_and_prediction_before_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, ref = fixture(root), self.reference()
            out = root / 'evaluation'
            verified, loaded = [], []
            original_sha, original_load = ref.sha, np.load

            def track_sha(path):
                if Path(path).parent == data.prediction_dir:
                    verified.append(Path(path).name)
                return original_sha(path)

            def track_load(path, *args, **kwargs):
                if Path(path).parent == data.prediction_dir:
                    loaded.append(Path(path).name)
                return original_load(path, *args, **kwargs)

            def guarded_target(*args):
                self.assertTrue(set(data.files).issubset(verified))
                self.assertEqual(len(loaded), 24)
                return target(*args)

            with mock.patch.object(EVALUATOR, 'load_reference', return_value=ref), \
                 mock.patch.object(ref, 'load_extractor', return_value=data.extractor), \
                 mock.patch.object(ref, 'sha', side_effect=track_sha), \
                 mock.patch.object(ref.np, 'load', side_effect=track_load), \
                 mock.patch.object(ref, 'read_target', side_effect=guarded_target) as target_calls:
                self.assertEqual(EVALUATOR.main(argv(data, out)), 0)
            self.assertEqual(target_calls.call_count, 24)
            summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
            result = json.loads((out / 'evaluation.json').read_text(encoding='utf-8'))
            self.assertTrue(summary['completed'])
            self.assertEqual(summary['evaluation_seal_sha256'], EVALUATOR.sha(out / 'evaluation_seal.json'))
            self.assertEqual(result['stage'], 'sparse_confirmation_24_scenes')
            self.assertEqual(result['branches'], list(EVALUATOR.BRANCHES))
            self.assertEqual(list(result['aggregate']), list(EVALUATOR.BRANCHES))
            self.assertEqual(len(result['per_scene']), 24)
            self.assertEqual(result['class_names'], list(data.extractor.CLASS_NAMES))
            self.assertEqual(result['raw_class_ids'], list(data.extractor.RAW_CLASS_IDS))
            self.assertFalse(result['formal_eligible'])
            self.assertFalse(result['auto_select_branch'])
            self.assertTrue(result['predictions_fully_sealed_before_target_read'])
            self.assertEqual(result['source_model_seed'], 20261106)
            self.assertEqual(result['residual_feature_seeds'], [])
            self.assertEqual(result['zero_union_policy'], 'zero_iou_in_all_class_macro')
            self.assertEqual((result['inner_seconds'], result['outer_seconds'], result['cpu_threads']), (120, 150, 4))
            aggregate = result['aggregate']
            for branch in EVALUATOR.BRANCHES:
                self.assertEqual(aggregate[branch]['comparisons']['versus_source']['reference_branch'], 'source')
            one = aggregate['source__l2_t1']['comparisons']
            self.assertEqual(one['versus_source']['transition']['corrected'], 24)
            self.assertEqual(one['versus_source']['transition']['damaged'], 24)
            ten = aggregate['source__l2_t10']['comparisons']
            self.assertEqual(ten['versus_source']['transition']['corrected'], 48)
            self.assertEqual(ten['versus_one_hop_same_lambda']['reference_branch'], 'source__l2_t1')
            self.assertEqual(ten['versus_one_hop_same_lambda']['transition']['corrected'], 24)
            scene = result['scenes'][0]
            self.assertEqual(result['per_scene'][scene]['branches']['source__l2_t10']['comparisons']
                             ['versus_one_hop_same_lambda']['transition']['corrected'], 1)
            with np.load(out / 'confusion.npz', allow_pickle=False) as data_file:
                self.assertEqual(data_file['scene_confusion'].shape, (24, 3, 57, 57))
                self.assertEqual(data_file['confusion'].shape, (3, 57, 57))
                self.assertEqual(tuple(data_file['branches']), EVALUATOR.BRANCHES)
                self.assertEqual(int(data_file['confusion'][2].sum()), 96)
            seal = json.loads((out / 'evaluation_seal.json').read_text(encoding='utf-8'))
            self.assertEqual(seal['reference_evaluator_sha256'], EVALUATOR.REFERENCE_SHA)
            self.assertEqual(seal['evaluator_sha256'], EVALUATOR.sha(EVALUATOR.__file__))
            for name, digest in seal['files'].items():
                self.assertEqual(EVALUATOR.sha(out / name), digest)
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                EVALUATOR.main(argv(data, out))
            for forbidden in (data.prediction_dir / 'evaluation', Path(data.data_root) / 'evaluation'):
                with self.assertRaisesRegex(ValueError, 'outside prediction and data'):
                    EVALUATOR.main(argv(data, forbidden))

    def test_corrupt_prediction_or_auxiliary_and_bad_summary_fail_before_targets(self):
        for damage in ('prediction', 'auxiliary', 'summary'):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                data, ref = fixture(root), self.reference()
                if damage == 'prediction':
                    (data.prediction_dir / data.records[-1]['path']).write_bytes(b'corrupted')
                elif damage == 'auxiliary':
                    (data.prediction_dir / 'checks.json').write_bytes(b'corrupted')
                else:
                    summary = json.loads((data.prediction_dir / 'summary.json').read_text(encoding='utf-8'))
                    summary['query_labels_read'] = True
                    write_json(data.prediction_dir / 'summary.json', summary)
                out = root / 'evaluation'
                with mock.patch.object(EVALUATOR, 'load_reference', return_value=ref), \
                     mock.patch.object(ref, 'load_extractor', return_value=data.extractor), \
                     mock.patch.object(ref, 'read_target', side_effect=AssertionError('real target read')) as calls:
                    self.assertEqual(EVALUATOR.main(argv(data, out)), 1)
                calls.assert_not_called()
                summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
                self.assertFalse(summary['completed'])
                self.assertFalse((out / 'evaluation_seal.json').exists())

    def test_partial_predictions_fail_before_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, ref = fixture(root), self.reference()
            with mock.patch.object(EVALUATOR, 'load_reference', return_value=ref), \
                 mock.patch.object(ref, 'load_extractor', return_value=data.extractor), \
                 mock.patch.object(ref, 'verify_predictions', return_value=({'files': {}}, [None] * 23)), \
                 mock.patch.object(ref, 'read_target', side_effect=AssertionError('target read')) as calls:
                self.assertEqual(EVALUATOR.main(argv(data, root / 'evaluation')), 1)
            calls.assert_not_called()

    def test_code_hashes_rechecked_after_target_access(self):
        for changed in ('evaluator', 'reference'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                data, ref = fixture(root), self.reference()
                out = root / 'evaluation'
                args = argv(data, out)
                changed_path = Path(EVALUATOR.__file__ if changed == 'evaluator' else REFERENCE).resolve()
                original_sha = EVALUATOR.sha
                state = {'target_accessed': False}

                def changing_sha(path):
                    if state['target_accessed'] and Path(path).resolve() == changed_path:
                        return '0' * 64
                    return original_sha(path)

                def synthetic_target(*args):
                    state['target_accessed'] = True
                    return target(*args)

                with mock.patch.object(EVALUATOR, 'load_reference', return_value=ref), \
                     mock.patch.object(EVALUATOR, 'sha', side_effect=changing_sha), \
                     mock.patch.object(ref, 'load_extractor', return_value=data.extractor), \
                     mock.patch.object(ref, 'read_target', side_effect=synthetic_target):
                    self.assertEqual(EVALUATOR.main(args), 1)
                summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
                self.assertIn('identity changed', summary['error']['message'])
                self.assertFalse((out / 'evaluation_seal.json').exists())

    def test_inner_timeout_produces_failed_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, ref = fixture(root), self.reference()
            out = root / 'evaluation'
            with mock.patch.object(EVALUATOR, 'INNER', 0.05), \
                 mock.patch.object(EVALUATOR, 'load_reference', return_value=ref), \
                 mock.patch.object(ref, 'cpu_four', side_effect=contextlib.nullcontext), \
                 mock.patch.object(EVALUATOR, 'run', side_effect=lambda *args: time.sleep(0.1)):
                self.assertEqual(EVALUATOR.main(argv(data, out)), 2)
            summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['status'], 'timeout')
            self.assertFalse(summary['completed'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
