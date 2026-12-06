import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('dual_representation_evaluator', HERE / 'evaluate.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

ROOT = HERE.parent
BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
LOCAL_REF = ROOT / 'norm_entropy' / 'evaluate.py'
REF = LOCAL_REF if LOCAL_REF.is_file() else BASE / 'work2_norm_entropy_20261107/code_evaluate_v1/evaluate.py'
LOCAL_PROTOCOL = ROOT / '固定双表示概率融合_支持选择与开发验证协议_20261108.md'
PROTOCOL = LOCAL_PROTOCOL if LOCAL_PROTOCOL.is_file() else ROOT / 'protocol_v1.md'


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def build(root):
    sel, pred, out = root / 'selection', root / 'prediction', root / 'evaluation'
    sel.mkdir(); pred.mkdir(); out.mkdir()
    worker = root / 'worker.py'; worker.write_text('pass\n', encoding='utf-8')
    model = sel / 'models.npz'; np.savez(model, x=np.zeros(1))
    inputs = dict(core='a' * 64, protocol=ev.PROTOCOL_SHA, worker=ev.sha(worker), cache_worker='b' * 64,
                  old_selection_seal='0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da',
                  old_selection_files={'models.npz': ev.sha(model), **{str(i): 'c' * 64 for i in range(5)}},
                  old_selection_inputs={'worker': 'd' * 64})
    write(sel / 'selection.json', dict(query_labels_read=False, source_model_saw_support=True,
          selection_is_unbiased_evaluation=False, fit_count=0, temperature_fit_count=0))
    write(sel / 'input_identity.json', dict(inputs=inputs, source_seed=20261106,
          source_model_state_sha256='a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b',
          source_model_loaded=False, source_model_forward_executed=False, source_model_update_count=0,
          query_labels_read=False, support_point_labels_read=True))
    for name in ('runtime.json', 'cost.json'):
        write(sel / name, {})
    select_seal = dict(schema_version=1, status='sealed', inputs=inputs,
                       files={p.name: ev.sha(p) for p in sel.iterdir()})
    write(sel / 'selection_seal.json', select_seal)
    sel_sha = ev.sha(sel / 'selection_seal.json')
    pred_inputs = dict(inputs, selection_seal=sel_sha, cache_seal=ev.CACHE_SHA['dev12'])
    ref = ev.load_reference(REF)
    write(pred / 'input_identity.json', dict(inputs=pred_inputs, source_seed=20261106,
          source_model_state_sha256=ref.MODEL_SHA, source_model_loaded=False,
          source_model_forward_executed=False, source_model_update_count=0,
          query_labels_read=False, support_point_labels_read=False))
    write(pred / 'runtime.json', {}); write(pred / 'cost.json', {})
    scenes = ['scene%04d_00' % i for i in range(12)]
    branches = np.asarray(ev.BRANCHES)
    rows = []
    for scene in scenes:
        ids = np.arange(4, dtype=np.int64)
        labels = np.tile(np.array([0, 1, 12, 13], dtype=np.uint8), (6, 1))
        prob = np.zeros((6, 4, 57), dtype=np.float32)
        for i in range(4): prob[:, i, labels[0, i]] = 1
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        np.savez(pred / paths['prediction'], scene=np.asarray(scene), point_id=ids, pred=labels, branches=branches)
        np.savez(pred / paths['sample'], scene=np.asarray(scene), point_id=ids, prob=prob, branches=branches)
        write(pred / paths['checks'], dict(query_labels_read=False, source_model_forward_executed=False,
              source_model_update_count=0, model_parameters_unchanged=True, source_zero_exact=True,
              source_zero_argmax_equal=True, point_id_is_raw_row=True, full_probability_saved=False,
              invalid_feature_rows=[3], invalid_feature_count=1, probability_sha256={b: 'a' * 64 for b in ev.BRANCHES},
              probability_hash_format=dict(algorithm='sha256', dtype='float32', byte_order='little',
                                           order='C', shape=[4, 57]), identical_single_mixture=True))
        rows.append(dict(scene=scene, points=4, paths=paths, sha256={k: ev.sha(pred / v) for k, v in paths.items()},
                         invalid_feature_count=1))
    seal = dict(schema_version=1, status='sealed', stage='dev12', branches=list(ev.BRANCHES), scenes=scenes,
                scene_predictions=rows, inputs=pred_inputs, selection_seal=sel_sha,
                query_labels_read=False, evaluation_performed=False, no_full_probability_saved=True,
                files={p.name: ev.sha(p) for p in pred.iterdir()})
    write(pred / 'prediction_seal.json', seal)
    write(pred / 'summary.json', dict(status='completed', completed=True, engineering_passed=True, stage='dev12',
          scene_count=12, query_labels_read=False, source_model_forward_executed=False, automatic_next_stage=False,
          prediction_seal_sha256=ev.sha(pred / 'prediction_seal.json'), selection_seal_sha256=sel_sha))
    args = SimpleNamespace(stage='dev12', prediction_dir=pred, prediction_seal_sha256=ev.sha(pred / 'prediction_seal.json'),
        selection_dir=sel, selection_seal_sha256=sel_sha, prediction_worker=worker,
        prediction_worker_sha256=ev.sha(worker), protocol=PROTOCOL, protocol_sha256=ev.PROTOCOL_SHA,
        reference_evaluator=REF, worker_sha256=ev.sha(ev.__file__))
    target_path = root / 'synthetic_target'; target_path.write_text('synthetic', encoding='utf-8')
    def target(_root, _scene, ids):
        return np.array([0, 1, 12, -1], dtype=np.int32), dict(path=str(target_path), sha256_after=ev.sha(target_path))
    return args, out, ref, target


def reseal(args, row=None):
    path = args.prediction_dir / 'prediction_seal.json'; seal = json.loads(path.read_text())
    if row is not None:
        seal['scene_predictions'][0] = row
        for key, name in row['paths'].items():
            row['sha256'][key] = ev.sha(args.prediction_dir / name)
            seal['files'][name] = row['sha256'][key]
    write(path, seal); args.prediction_seal_sha256 = ev.sha(path)
    summary_path = args.prediction_dir / 'summary.json'; summary = json.loads(summary_path.read_text())
    summary['prediction_seal_sha256'] = args.prediction_seal_sha256; write(summary_path, summary)


class TestEvaluator(unittest.TestCase):
    def test_complete_metrics_and_one_read_per_scene(self):
        with tempfile.TemporaryDirectory() as d:
            args, out, ref, target = build(Path(d))
            with mock.patch.object(ref, 'read_target', side_effect=target) as read:
                flags = [False]; ev.run(args, out, ref, flags)
            self.assertTrue(flags[0]); self.assertEqual(read.call_count, 12)
            result = json.loads((out / 'evaluation.json').read_text(encoding='utf-8'))
            self.assertEqual(result['target_coverage']['ignored_points'], 12)
            self.assertEqual(result['aggregate']['source']['metrics']['evaluated_points'], 36)
            self.assertEqual(len(result['leave_one_scan']), 12)
            self.assertEqual(len(json.loads((out / 'evaluation_seal.json').read_text())['files']), 5)

    def test_bad_external_hash_never_reads_target(self):
        with tempfile.TemporaryDirectory() as d:
            args, out, ref, _ = build(Path(d)); args.selection_seal_sha256 = '0' * 64
            with mock.patch.object(ref, 'read_target') as read:
                with self.assertRaises(ValueError): ev.run(args, out, ref, [False])
                read.assert_not_called()

    def test_tamper_after_initial_read_never_reads_target(self):
        with tempfile.TemporaryDirectory() as d:
            args, out, ref, _ = build(Path(d)); original = ev.verify_files; count = [0]
            def verify(ref_, root, name, seal, digest):
                count[0] += 1
                if count[0] == 3:
                    (args.prediction_dir / 'cost.json').write_text('{} modified')
                return original(ref_, root, name, seal, digest)
            with mock.patch.object(ev, 'verify_files', side_effect=verify), mock.patch.object(ref, 'read_target') as read:
                with self.assertRaises(ValueError): ev.run(args, out, ref, [False])
                read.assert_not_called()

    def test_wrong_branches_or_sample_rejected(self):
        for kind in ('branches', 'sample'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                args, out, ref, _ = build(Path(d))
                seal = json.loads((args.prediction_dir / 'prediction_seal.json').read_text())
                row = seal['scene_predictions'][0]; path = args.prediction_dir / row['paths']['sample']
                with np.load(path) as obj: data = {k: obj[k] for k in obj.files}
                if kind == 'branches': data['branches'] = np.asarray(ev.BRANCHES[::-1])
                else: data['prob'][0, 0, :] = 0
                np.savez(path, **data); reseal(args, row)
                with mock.patch.object(ref, 'read_target') as read:
                    with self.assertRaises(ValueError): ev.run(args, out, ref, [False])
                    read.assert_not_called()

    def test_wrong_source_fallback_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            args, out, ref, _ = build(Path(d))
            seal = json.loads((args.prediction_dir / 'prediction_seal.json').read_text())
            row = seal['scene_predictions'][0]; path = args.prediction_dir / row['paths']['prediction']
            with np.load(path) as obj: data = {k: obj[k] for k in obj.files}
            data['pred'][2, 3] = 20; np.savez(path, **data); reseal(args, row)
            with mock.patch.object(ref, 'read_target') as read:
                with self.assertRaises(ValueError): ev.run(args, out, ref, [False])
                read.assert_not_called()


if __name__ == '__main__':
    unittest.main()
