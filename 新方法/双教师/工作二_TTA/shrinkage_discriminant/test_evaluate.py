import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

spec = importlib.util.spec_from_file_location('shrinkage_evaluator', Path(__file__).with_name('evaluate.py'))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
LOCAL_REF = ROOT / 'norm_entropy' / 'evaluate.py'
REF = LOCAL_REF if LOCAL_REF.is_file() else BASE / 'work2_norm_entropy_20261107/code_evaluate_v1/evaluate.py'
LOCAL_PROTOCOL = ROOT / '原始特征共享收缩判别_固定支持选择与开发验证协议_20261109.md'
PROTOCOL = LOCAL_PROTOCOL if LOCAL_PROTOCOL.is_file() else ROOT / 'protocol_v1.md'


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def selection():
    variants, merged = {}, [dict(variant=None, alpha=0., rho=None, temperature=None, nll=1.)]
    for v in ev.VARIANTS:
        param = 'lambda_rel' if v == 'raw' else 'rho'
        values = {'raw': (.01, .1, 1.), 'shrinkage': (.01, .1), 'isotropic': (1.,)}[v]
        grid = [dict(alpha=0., temperature=None, nll=1., **{param: None})]
        for ridge in values:
            for alpha in (.05, .1, .2, .4):
                nll = .8 if (v, ridge, alpha) == ('shrinkage', .1, .1) else 1.1
                row = dict(alpha=alpha, temperature=1., nll=nll, **{param: ridge})
                grid.append(row)
                if v != 'raw':
                    merged.append(dict(variant=v, **row))
        chosen = grid[6] if v == 'shrinkage' else grid[0]
        variants[v] = dict(alpha=chosen['alpha'], temperature=chosen['temperature'], baseline_nll=1.,
                           selected_nll=chosen['nll'], improvement=1. - chosen['nll'], grid=grid,
                           **{param: chosen[param]})
    return dict(variants=variants, grid=merged,
                winner=dict(variant='shrinkage', alpha=.1, rho=.1, temperature=1., nll=.8),
                baseline_nll=1., selected_nll=.8, improvement=.2, source_model_saw_support=True,
                selection_is_unbiased_evaluation=False, query_labels_read=False,
                old_models_sha256='e' * 64,
                projection_sha256='be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777',
                fit_count=574, temperature_fit_count=3)


def build(root):
    sel, pred, out = root / 'selection', root / 'prediction', root / 'evaluation'
    sel.mkdir(); pred.mkdir(); out.mkdir()
    worker = root / 'worker.py'; worker.write_text('pass\n', encoding='utf-8')
    np.savez(sel / 'models.npz', x=np.zeros(1))
    np.savez(sel / 'support_oof.npz', sensitive=np.zeros(1))
    inputs = dict(core=ev.CORE_SHA, protocol=ev.PROTOCOL_SHA, worker=ev.sha(worker), **ev.FIXED_INPUTS,
                  old_selection_files={'models.npz': 'e' * 64, **{str(i): 'c' * 64 for i in range(5)}},
                  old_selection_inputs={'worker': 'd' * 64})
    write(sel / 'selection.json', selection())
    ref = ev.load_reference(REF)
    identity = dict(source_seed=20261106, source_model_state_sha256=ref.MODEL_SHA, source_model_loaded=False,
                    source_model_forward_executed=False, source_model_update_count=0, query_labels_read=False)
    write(sel / 'input_identity.json', dict(identity, inputs=inputs, support_point_labels_read=True))
    for name in ('runtime.json', 'cost.json'):
        write(sel / name, {})
    seal = dict(schema_version=1, status='sealed', stage='select', query_labels_read=False,
                inputs=inputs, files={p.name: ev.sha(p) for p in sel.iterdir()})
    write(sel / 'selection_seal.json', seal)
    sel_sha = ev.sha(sel / 'selection_seal.json')
    pred_inputs = dict(inputs, selection_seal=sel_sha, cache_seal=ev.CACHE_SHA['dev12'])
    write(pred / 'input_identity.json', dict(identity, inputs=pred_inputs, support_point_labels_read=False))
    write(pred / 'runtime.json', {}); write(pred / 'cost.json', {})
    scenes = ['scene%04d_00' % i for i in range(12)]
    branches = np.asarray(ev.BRANCHES)
    rows = []
    for scene in scenes:
        ids = np.arange(4, dtype=np.int64)
        labels = np.tile(np.array([0, 1, 12, 13], dtype=np.uint8), (6, 1))
        labels[3, 0] = labels[5, 0] = 2
        prob = np.zeros((6, 4, 57), dtype=np.float32)
        for b in range(6):
            prob[b, np.arange(4), labels[b]] = 1
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        np.savez(pred / paths['prediction'], scene=np.asarray(scene), point_id=ids, pred=labels, branches=branches)
        np.savez(pred / paths['sample'], scene=np.asarray(scene), point_id=ids, prob=prob, branches=branches)
        hashes = {b: ('b' if b in ('shrinkage_lda', 'support_selected') else 'a') * 64 for b in ev.BRANCHES}
        write(pred / paths['checks'], dict(query_labels_read=False, source_model_forward_executed=False,
              source_model_update_count=0, model_parameters_unchanged=True, source_zero_exact=True,
              source_zero_argmax_equal=True, point_id_is_raw_row=True, full_probability_saved=False,
              invalid_feature_rows=[3], invalid_feature_count=1,
              invalid_rows_by_variant=dict(raw=[3], shrinkage=[2, 3], isotropic=[3]),
              cpu_gpu_score_max_abs=dict(raw=None, shrinkage=1e-10, isotropic=None), selected_branch='shrinkage_lda',
              selected_exact=True, probability_sha256=hashes,
              probability_hash_format=dict(algorithm='sha256', dtype='float32', byte_order='little',
                                           order='C', shape=[4, 57])))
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


def reseal(args, row):
    path = args.prediction_dir / 'prediction_seal.json'; seal = json.loads(path.read_text())
    for key, name in row['paths'].items():
        row['sha256'][key] = ev.sha(args.prediction_dir / name)
        seal['files'][name] = row['sha256'][key]
    seal['scene_predictions'][0] = row
    write(path, seal); args.prediction_seal_sha256 = ev.sha(path)
    summary_path = args.prediction_dir / 'summary.json'; summary = json.loads(summary_path.read_text())
    summary['prediction_seal_sha256'] = args.prediction_seal_sha256; write(summary_path, summary)


class TestEvaluator(unittest.TestCase):
    def test_complete_metrics_and_one_read_per_scene(self):
        with tempfile.TemporaryDirectory() as d:
            args, out, ref, target = build(Path(d))
            load = np.load
            def guarded(path, *a, **kw):
                self.assertNotEqual(Path(path).name, 'support_oof.npz')
                return load(path, *a, **kw)
            with mock.patch.object(ref, 'read_target', side_effect=target) as read, mock.patch.object(ev.np, 'load', side_effect=guarded):
                flags = [False]; ev.run(args, out, ref, flags)
            self.assertTrue(flags[0]); self.assertEqual(read.call_count, 12)
            result = json.loads((out / 'evaluation.json').read_text(encoding='utf-8'))
            self.assertEqual(result['target_coverage']['ignored_points'], 12)
            self.assertEqual(result['aggregate']['source']['metrics']['evaluated_points'], 36)
            self.assertEqual(len(result['leave_one_scan']), 12)
            changes = result['aggregate']['shrinkage_lda']['comparisons']['vs_source']['transition']
            self.assertEqual((changes['corrected'], changes['damaged'], changes['changed']), (0, 12, 12))
            self.assertAlmostEqual(result['aggregate']['source']['metrics']['base_iou'], 100 * 2 / 12)
            self.assertAlmostEqual(result['aggregate']['source']['metrics']['novel_iou'], 100 / 45)
            for branch in ev.BRANCHES:
                self.assertEqual(set(result['aggregate'][branch]['comparisons']), {'vs_source', 'vs_original_linear'})
                self.assertIn('delta_pp_vs_original_linear', result['aggregate'][branch])
            seal = json.loads((out / 'evaluation_seal.json').read_text())
            self.assertEqual(len(seal['files']), 5); self.assertNotIn('inputs', seal)

    def test_bad_external_hash_and_tampered_oof_never_read_target(self):
        for kind in ('seal', 'oof'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                args, out, ref, _ = build(Path(d))
                if kind == 'seal': args.selection_seal_sha256 = '0' * 64
                else: (args.selection_dir / 'support_oof.npz').write_bytes(b'changed')
                with mock.patch.object(ref, 'read_target') as read:
                    with self.assertRaises(ValueError): ev.run(args, out, ref, [False])
                    read.assert_not_called()

    def test_tamper_before_second_check_never_reads_target(self):
        with tempfile.TemporaryDirectory() as d:
            args, out, ref, _ = build(Path(d)); original = ev.verify_files; count = [0]
            def verify(ref_, root, name, seal, digest):
                count[0] += 1
                if count[0] == 3: (args.prediction_dir / 'cost.json').write_text('{} modified')
                return original(ref_, root, name, seal, digest)
            with mock.patch.object(ev, 'verify_files', side_effect=verify), mock.patch.object(ref, 'read_target') as read:
                with self.assertRaises(ValueError): ev.run(args, out, ref, [False])
                read.assert_not_called()

    def test_invalid_prediction_checks_never_read_target(self):
        for kind in ('selected', 'variant_invalid', 'raw_extra', 'zero_alpha', 'scores', 'scores_none', 'sample'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                args, out, ref, _ = build(Path(d))
                seal = json.loads((args.prediction_dir / 'prediction_seal.json').read_text())
                row = seal['scene_predictions'][0]
                if kind in ('selected', 'variant_invalid', 'raw_extra', 'scores', 'scores_none'):
                    path = args.prediction_dir / row['paths']['checks']; checks = json.loads(path.read_text())
                    if kind == 'selected': checks['selected_branch'] = 'source'
                    elif kind == 'variant_invalid': checks['invalid_rows_by_variant']['shrinkage'].append(0)
                    elif kind == 'raw_extra': checks['invalid_rows_by_variant']['raw'].append(1)
                    elif kind == 'scores_none': checks['cpu_gpu_score_max_abs']['shrinkage'] = None
                    else: checks['cpu_gpu_score_max_abs']['shrinkage'] = 1e-7
                    write(path, checks)
                else:
                    path = args.prediction_dir / row['paths']['prediction']
                    with np.load(path, allow_pickle=False) as obj: data = {k: obj[k] for k in obj.files}
                    data['pred'][2 if kind == 'zero_alpha' else 3, 1] = 20
                    np.savez(path, **data)
                reseal(args, row)
                with mock.patch.object(ref, 'read_target') as read:
                    with self.assertRaises(ValueError): ev.run(args, out, ref, [False])
                    read.assert_not_called()

    def test_all_sample_rows_invalid_allows_missing_score_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            args, out, ref, target = build(Path(d))
            seal = json.loads((args.prediction_dir / 'prediction_seal.json').read_text())
            row = seal['scene_predictions'][0]
            for key, array_name in (('prediction', 'pred'), ('sample', 'prob')):
                path = args.prediction_dir / row['paths'][key]
                with np.load(path, allow_pickle=False) as obj:
                    data = {k: obj[k] for k in obj.files}
                data[array_name][3] = data[array_name][0]
                data[array_name][5] = data[array_name][0]
                np.savez(path, **data)
            path = args.prediction_dir / row['paths']['checks']
            checks = json.loads(path.read_text())
            checks['invalid_rows_by_variant']['shrinkage'] = list(range(4))
            checks['cpu_gpu_score_max_abs']['shrinkage'] = None
            checks['probability_sha256']['shrinkage_lda'] = checks['probability_sha256']['source']
            checks['probability_sha256']['support_selected'] = checks['probability_sha256']['source']
            write(path, checks)
            reseal(args, row)
            with mock.patch.object(ref, 'read_target', side_effect=target) as read:
                ev.run(args, out, ref, [False])
            self.assertEqual(read.call_count, 12)

    def test_selection_tie_and_source_threshold(self):
        value = selection()
        for row in value['grid']:
            if row['alpha'] == .05 and row['rho'] in (.01, 1.):
                row['nll'] = .8
        for variant in ('shrinkage', 'isotropic'):
            local = value['variants'][variant]
            for row in local['grid']:
                if row['alpha'] == .05 and row['rho'] in (.01, 1.):
                    row['nll'] = .8
            local.update(alpha=.05, rho=.01 if variant == 'shrinkage' else 1., temperature=1.,
                         selected_nll=.8, improvement=.2)
        value['winner'] = dict(variant='isotropic', rho=1., temperature=1., alpha=.05, nll=.8)
        value['fit_count'] = 575
        ev.validate_selection(value)
        value = selection()
        for row in value['grid']:
            row['nll'] = 1. - 5e-13 if row['alpha'] else 1.
        for local in value['variants'].values():
            for row in local['grid']:
                row['nll'] = 1. - 5e-13 if row['alpha'] else 1.
            local.update(alpha=0., temperature=None, selected_nll=1., improvement=0.)
            local['lambda_rel' if 'lambda_rel' in local else 'rho'] = None
        value.update(winner=dict(variant=None, rho=None, temperature=None, alpha=0., nll=1.),
                     selected_nll=1., improvement=0., fit_count=573)
        ev.validate_selection(value)

    def test_selection_rejects_bad_winner_counts_and_ties(self):
        valid = selection(); ev.validate_selection(valid)
        for kind in ('winner', 'fit', 'grid'):
            value = selection()
            if kind == 'winner': value['winner']['variant'] = 'raw'
            elif kind == 'fit': value['fit_count'] = 573
            else: value['grid'][1]['nll'] = .1
            with self.subTest(kind=kind), self.assertRaises(ValueError): ev.validate_selection(value)


if __name__ == '__main__':
    unittest.main()
