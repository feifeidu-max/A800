"""Synthetic-only tests of sealed five-branch evaluation."""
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
spec = importlib.util.spec_from_file_location('_standard_evaluation_test', HERE / 'evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def fixture(root, ref):
    data_root, pred_dir = root / 'data', root / 'predictions'
    pred_dir.mkdir()
    extractor = ref.load_extractor(FEATURE_IO, ref.EXTRACTOR_SHA)
    ids = np.arange(6, dtype=np.int64)
    raw = np.asarray([extractor.RAW_CLASS_IDS[i] for i in (0, 0, 1, 12, 12, 13)], np.int32)
    pred = np.asarray([[0, 0, 1, 13, 12, 0],
                       [0, 12, 1, 12, 12, 13],
                       [0, 0, 1, 12, 13, 13],
                       [0, 12, 1, 13, 12, 13],
                       [0, 0, 1, 12, 12, 13]], dtype=np.uint8)
    files, rows, plan_rows = {}, [], []
    for scene in ref.SCENES:
        directory = data_root / 'val' / scene; directory.mkdir(parents=True)
        np.save(directory / 'segment200.npy', raw)
        plan_rows.append(dict(scene=scene, physical_room=scene[:9]))
        name = 'predictions_' + scene + '.npz'
        np.savez(pred_dir / name, scene=np.asarray(scene), point_id=ids, pred=pred, branches=np.asarray(evaluator.BRANCHES))
        files[name] = evaluator.sha(pred_dir / name)
        rows.append(dict(scene=scene, n_points=len(ids), path=name, sha256=files[name]))
    plan = root / 'plan.json'
    write(plan, dict(schema_version=1, partition='validation_development', split='val', source_seed=20261106,
                     num_classes=57, num_base=12, data_root=str(data_root.resolve()), scenes=plan_rows,
                     labels_read=False, selection_used_labels=False, selection_used_predictions=False))
    protocol = root / 'protocol.txt'; protocol.write_text('synthetic protocol', encoding='utf-8')
    seal = pred_dir / 'prediction_seal.json'
    write(seal, dict(schema_version=1, status='sealed', branches=list(evaluator.BRANCHES),
                     inputs=dict(scene_plan=evaluator.sha(plan), protocol=evaluator.sha(protocol),
                                 source_cache=evaluator.SOURCE_CACHE_SHA, baseline_predictions=evaluator.BASELINE_SHA,
                                 view_cache='a' * 64, worker='b' * 64), files=files, scene_predictions=rows,
                     query_labels_read=False, query_targets_read=False, evaluation_performed=False))
    return dict(data_root=data_root, pred_dir=pred_dir, plan=plan, seal=seal, protocol=protocol, rows=rows)


def argv(d, out):
    values = dict(prediction_dir=d['pred_dir'], prediction_seal_sha256=evaluator.sha(d['seal']),
                  scene_plan=d['plan'], scene_plan_sha256=evaluator.sha(d['plan']), data_root=d['data_root'],
                  extractor=FEATURE_IO, extractor_sha256=evaluator.sha(FEATURE_IO), protocol=d['protocol'],
                  protocol_sha256=evaluator.sha(d['protocol']), worker_sha256=evaluator.sha(evaluator.__file__),
                  out_dir=out, reference_evaluator=REFERENCE, reference_evaluator_sha256=evaluator.sha(REFERENCE))
    return [part for key, value in values.items() for part in ('--' + key.replace('_', '-'), str(value))]


class EvaluationTests(unittest.TestCase):
    def test_all_predictions_checked_before_labels_and_comparisons(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
            data = fixture(root, ref); out = root / 'evaluation'
            loaded = []
            real_load, real_target = ref.np.load, ref.read_target
            def track(path, *args, **kwargs):
                if Path(path).parent == data['pred_dir']:
                    loaded.append(Path(path).name)
                return real_load(path, *args, **kwargs)
            def target(*args):
                self.assertEqual(len(loaded), 12)
                return real_target(*args)
            with mock.patch.object(ref, 'PLAN_SHA', evaluator.sha(data['plan'])), \
                 mock.patch.object(ref, 'DATA_ROOT', str(data['data_root'])), \
                 mock.patch.object(ref, 'read_target', side_effect=target) as accesses, \
                 mock.patch.object(ref.np, 'load', side_effect=track), \
                 mock.patch.object(evaluator, 'PROTOCOL_SHA', evaluator.sha(data['protocol'])), \
                 mock.patch.object(evaluator, 'load_reference', return_value=ref):
                self.assertEqual(evaluator.main(argv(data, out)), 0)
            self.assertEqual(accesses.call_count, 12)
            result = json.loads((out / 'evaluation.json').read_text())
            self.assertEqual(result['stage'], 'standard_two_view_voting_dev12')
            self.assertEqual(list(result['aggregate']), list(evaluator.BRANCHES))
            self.assertFalse(result['formal_eligible']); self.assertTrue(result['historical_validation_exposure'])
            self.assertEqual((result['source_seed'], result['secondview_seed']), (20261106, 20261107))
            for branch in evaluator.BRANCHES:
                self.assertEqual(result['aggregate'][branch]['comparisons']['vs_source']['reference_branch'], 'source')
            comparison = result['aggregate']['rotate_vote']['comparisons']['vs_two0_vote']
            self.assertEqual(comparison['reference_branch'], 'two0_vote')
            self.assertEqual(comparison['transition']['corrected'], 24)
            self.assertEqual(comparison['transition']['damaged'], 0)
            self.assertEqual(result['per_scene'][ref.SCENES[0]]['branches']['rotate_vote']['comparisons']
                             ['vs_two0_vote']['transition']['corrected'], 2)
            with np.load(out / 'confusion.npz', allow_pickle=False) as data:
                self.assertEqual(data['confusion'].shape, (5, 57, 57))
                self.assertEqual(data['scene_confusion'].shape, (12, 5, 57, 57))
            seal = json.loads((out / 'evaluation_seal.json').read_text())
            for name, digest in seal['files'].items():
                self.assertEqual(evaluator.sha(out / name), digest)

    def test_tampered_prediction_rejected_before_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
            data = fixture(root, ref); out = root / 'failed'
            (data['pred_dir'] / data['rows'][-1]['path']).write_bytes(b'tampered')
            with mock.patch.object(ref, 'PLAN_SHA', evaluator.sha(data['plan'])), \
                 mock.patch.object(ref, 'DATA_ROOT', str(data['data_root'])), \
                 mock.patch.object(ref, 'read_target', side_effect=AssertionError('target opened')) as accesses, \
                 mock.patch.object(evaluator, 'PROTOCOL_SHA', evaluator.sha(data['protocol'])), \
                 mock.patch.object(evaluator, 'load_reference', return_value=ref):
                self.assertEqual(evaluator.main(argv(data, out)), 1)
            accesses.assert_not_called()
            self.assertFalse(json.loads((out / 'summary.json').read_text())['completed'])
            self.assertFalse((out / 'evaluation_seal.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
