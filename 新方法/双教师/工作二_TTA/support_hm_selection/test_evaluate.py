import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ev = load('support_hm_evaluate', HERE / 'evaluate.py')
BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
LOCAL_REF = ROOT / 'norm_entropy' / 'evaluate.py'
REF = LOCAL_REF if LOCAL_REF.is_file() else BASE / 'work2_norm_entropy_20261107/code_evaluate_v1/evaluate.py'
LOCAL_PROTOCOL = ROOT / '支持IoU_HM选择规则消融_固定协议_20261109.md'
PROTOCOL = LOCAL_PROTOCOL if LOCAL_PROTOCOL.is_file() else ROOT / 'protocol_v1.md'


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')


def make_selection():
    variants = {}
    old_grid = [dict(variant=None, alpha=0., lambda_rel=None, temperature=None, nll=1.)]
    for variant in ev.VARIANTS:
        local = [dict(alpha=0., lambda_rel=None, temperature=None, nll=1.)]
        for ridge in (.01, .1, 1.):
            for alpha in (.05, .1, .2, .4):
                nll = .8 if (variant, ridge, alpha) == ('l2', .1, .1) else 1.1
                row = dict(alpha=alpha, lambda_rel=ridge, temperature=1., nll=nll)
                local.append(row)
                old_grid.append(dict(variant=variant, **row))
        chosen = local[6] if variant == 'l2' else local[0]
        variants[variant] = dict(alpha=chosen['alpha'], lambda_rel=chosen['lambda_rel'],
                                 temperature=chosen['temperature'], grid=local)
    rows = []
    for oldrow in old_grid:
        row = dict(oldrow)
        score = 20. if (row['variant'], row['lambda_rel'], row['alpha']) == ('l2', .1, .1) else 10.
        row['support_metrics'] = dict(base_iou=score, novel_iou=score, hm=score, accuracy=score)
        rows.append(row)
    winner = next(row for row in rows if row['support_metrics']['hm'] == 20.)
    return dict(grid=rows, winner=winner, variants=variants, source_metrics=rows[0]['support_metrics'],
                selected_metrics=winner['support_metrics'], improvement_hm=10., candidate_prediction_sha256=['a'*64]*37,
                raw_tuple=dict(variant=None, lambda_rel=None, temperature=None, alpha=0.),
                nll_winner=dict(variant='l2', lambda_rel=.1, temperature=1., alpha=.1), duplicate_of='nll_selected',
                old_selection_seal=ev.OLD_SELECTION_SHA, projection_sha256=ev.PROJECTION_SHA,
                model_reused='l2', fit_count=0, final_fit_count=0,
                oof_fit_count=0, temperature_fit_count=0, query_labels_read=False, source_model_saw_support=True,
                selection_is_unbiased_evaluation=False)


def build(root):
    sel, pred, out = root / 'selection', root / 'prediction', root / 'evaluation'
    sel.mkdir(); pred.mkdir(); out.mkdir()
    worker = root / 'worker.py'
    worker.write_text('pass\n', encoding='utf-8')
    old_files = ev.OLD_FILES.copy()
    inputs = dict(core=ev.CORE_SHA, protocol=ev.PROTOCOL_SHA, worker=ev.sha(worker), **ev.FIXED_INPUTS,
                  old_selection_files=old_files, old_selection_inputs=dict(worker=ev.OLD_WORKER_SHA,
                  core=ev.OLD_CORE_SHA, protocol=ev.OLD_PROTOCOL_SHA))
    selection = make_selection(); selection['old_selection_files'] = old_files
    write(sel / 'selection.json', selection)
    np.savez(sel / 'support_oof.npz', ignored=np.zeros(1))
    np.savez(sel / 'models.npz', ignored=np.zeros(1))
    ref = ev.load_reference(REF)
    common = dict(source_seed=20261106, source_model_state_sha256=ref.MODEL_SHA, source_model_loaded=False,
                  source_model_forward_executed=False, source_model_update_count=0, query_labels_read=False)
    write(sel / 'input_identity.json', dict(common, inputs=inputs, support_point_labels_read=True))
    write(sel / 'runtime.json', {}); write(sel / 'cost.json', {})
    write(sel / 'selection_seal.json', dict(schema_version=1, status='sealed', stage='select', query_labels_read=False,
          inputs=inputs, files={p.name: ev.sha(p) for p in sel.iterdir()}))
    sel_sha = ev.sha(sel / 'selection_seal.json')
    pinputs = dict(inputs, selection_seal=sel_sha, cache_seal=ev.CACHE_SHA['dev12'])
    write(pred / 'input_identity.json', dict(common, inputs=pinputs, support_point_labels_read=False))
    write(pred / 'runtime.json', {}); write(pred / 'cost.json', {})
    scenes = ['scene%04d_00' % i for i in range(12)]
    rows = []
    for scene in scenes:
        ids = np.arange(4, dtype=np.int64)
        labels = np.tile(np.array([0, 1, 12, 13], dtype=np.uint8), (5, 1))
        labels[3:, 0] = 2
        prob = np.zeros((5, 4, 57), dtype=np.float32)
        for b in range(5):
            prob[b, np.arange(4), labels[b]] = 1
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        np.savez(pred / paths['prediction'], scene=np.asarray(scene), point_id=ids, pred=labels, branches=np.asarray(ev.BRANCHES))
        np.savez(pred / paths['sample'], scene=np.asarray(scene), point_id=ids, prob=prob, branches=np.asarray(ev.BRANCHES))
        hashes = {b: ('b' if b in ('nll_selected', 'hm_selected') else 'a')*64 for b in ev.BRANCHES}
        write(pred / paths['checks'], dict(query_labels_read=False, source_model_forward_executed=False,
              source_model_update_count=0, model_parameters_unchanged=True, source_zero_exact=True,
              source_zero_argmax_equal=True, point_id_is_raw_row=True, full_probability_saved=False,
              invalid_feature_rows=[3], invalid_feature_count=1,
              invalid_rows_by_variant=dict(original_linear=[3], nll_selected=[3], hm_selected=[3]),
              cpu_gpu_score_max_abs=dict(original_linear=None, nll_selected=1e-10, hm_selected=1e-10),
              selected_branch='hm_selected', selected_exact=True, duplicate_of='nll_selected', probability_sha256=hashes,
              probability_hash_format=dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[4, 57])))
        rows.append(dict(scene=scene, points=4, paths=paths, sha256={k: ev.sha(pred / v) for k, v in paths.items()},
                         invalid_feature_count=1))
    write(pred / 'prediction_seal.json', dict(schema_version=1, status='sealed', stage='dev12', branches=list(ev.BRANCHES),
          scenes=scenes, scene_predictions=rows, inputs=pinputs, selection_seal=sel_sha, query_labels_read=False,
          evaluation_performed=False, no_full_probability_saved=True, files={p.name: ev.sha(p) for p in pred.iterdir()}))
    psha = ev.sha(pred / 'prediction_seal.json')
    write(pred / 'summary.json', dict(status='completed', completed=True, engineering_passed=True, stage='dev12',
          scene_count=12, query_labels_read=False, source_model_forward_executed=False, automatic_next_stage=False,
          prediction_seal_sha256=psha, selection_seal_sha256=sel_sha))
    args = SimpleNamespace(stage='dev12', prediction_dir=pred, prediction_seal_sha256=psha, selection_dir=sel,
        selection_seal_sha256=sel_sha, prediction_worker=worker, prediction_worker_sha256=ev.sha(worker),
        protocol=PROTOCOL, protocol_sha256=ev.PROTOCOL_SHA, reference_evaluator=REF, worker_sha256=ev.sha(ev.__file__))
    target = root / 'synthetic_target'; target.write_text('synthetic', encoding='utf-8')
    def read_target(_root, _scene, ids):
        return np.array([0, 2, 12, -1], dtype=np.int32), dict(path=str(target), sha256_after=ev.sha(target))
    return args, out, ref, read_target


class TestEvaluation(unittest.TestCase):
    def test_complete_and_recheck_barrier(self):
        with tempfile.TemporaryDirectory() as d:
            args, out, ref, target = build(Path(d))
            load_npz = np.load
            def guarded(path, *a, **kw):
                self.assertNotEqual(Path(path).name, 'support_oof.npz')
                return load_npz(path, *a, **kw)
            with mock.patch.object(ev, 'WORKER_SHA', ev.sha(args.prediction_worker)), mock.patch.object(ref, 'read_target', side_effect=target) as read, mock.patch.object(ev.np, 'load', side_effect=guarded):
                labels = [False]; ev.run(args, out, ref, labels)
            self.assertTrue(labels[0]); self.assertEqual(read.call_count, 12)
            result = json.loads((out / 'evaluation.json').read_text(encoding='utf-8'))
            self.assertEqual(result['stage'], 'support_hm_selection_dev12')
            self.assertEqual(result['target_coverage']['ignored_points'], 12)
            self.assertEqual(len(result['leave_one_scan']), 12)
            trans = result['aggregate']['hm_selected']['comparisons']['vs_source']['transition']
            self.assertEqual((trans['corrected'], trans['damaged'], trans['net_corrected']), (0, 12, -12))
            self.assertEqual(len(json.loads((out / 'evaluation_seal.json').read_text())['files']), 5)
        with tempfile.TemporaryDirectory() as d:
            args, out, ref, _ = build(Path(d)); original = ev.verify_files; count = [0]
            def alter(ref_, root, name, seal, digest):
                count[0] += 1
                if count[0] == 3:
                    (args.prediction_dir / 'cost.json').write_text('changed')
                return original(ref_, root, name, seal, digest)
            with mock.patch.object(ev, 'WORKER_SHA', ev.sha(args.prediction_worker)), mock.patch.object(ev, 'verify_files', side_effect=alter), mock.patch.object(ref, 'read_target') as read:
                with self.assertRaises(ValueError): ev.run(args, out, ref, [False])
                read.assert_not_called()

    def test_grid_ties_and_fallback(self):
        rows = make_selection()['grid']
        self.assertEqual(ev.validate_grid(rows)['variant'], 'l2')
        for row in rows:
            row['support_metrics'] = dict(base_iou=10., novel_iou=10., hm=10., accuracy=10.)
        self.assertIsNone(ev.validate_grid(rows)['variant'])
        for row in rows:
            if row['variant'] in ('raw', 'l2'):
                row['support_metrics'] = dict(base_iou=20., novel_iou=20., hm=20., accuracy=20.)
        winner = ev.validate_grid(rows)
        self.assertEqual((winner['variant'], winner['alpha'], winner['lambda_rel']), ('raw', .05, 1.))

    def test_help_python_isolated(self):
        result = subprocess.run([sys.executable, '-I', '-B', str(HERE / 'evaluate.py'), '--help'],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('--wall', result.stdout)
        self.assertIn('--stage {dev12,dev24}', result.stdout)


if __name__ == '__main__':
    unittest.main()
