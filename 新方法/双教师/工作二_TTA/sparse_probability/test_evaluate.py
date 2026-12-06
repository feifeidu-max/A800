"""Six synthetic tests of the 15-arm sparse-probability evaluator."""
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
spec = importlib.util.spec_from_file_location('_sparse_evaluator_tests', HERE / 'evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def build(root, ref):
    data_root, pred_dir = root / 'data', root / 'predictions'
    pred_dir.mkdir()
    extractor = ref.load_extractor(FEATURE_IO, ref.EXTRACTOR_SHA)
    ids = np.arange(8, dtype=np.int64)
    unused = next(i for i in range(200) if i not in extractor.RAW_CLASS_IDS)
    raw = np.asarray([extractor.RAW_CLASS_IDS[i] for i in (0, 0, 1, 12, 12, 13)] + [unused, -1], np.int32)
    base = np.asarray([0, 0, 1, 13, 12, 0, 7, 8], np.uint8)
    pred = np.tile(base, (15, 1))
    pred[1] = [0, 12, 1, 12, 12, 13, 7, 8]
    pred[2] = [0, 0, 1, 12, 12, 13, 7, 8]
    pred[5] = [0, 12, 1, 13, 12, 13, 7, 8]
    pred[6] = [0, 0, 1, 12, 12, 13, 7, 8]
    pred[7] = [0, 0, 1, 13, 12, 13, 7, 8]
    pred[10] = [0, 0, 1, 12, 12, 13, 7, 8]
    pred[13] = [0, 12, 1, 12, 12, 13, 7, 8]
    pred[14] = [0, 0, 1, 12, 12, 13, 7, 8]
    files, pred_rows, plan_rows = {}, [], []
    for scene in ref.SCENES:
        directory = data_root / 'val' / scene; directory.mkdir(parents=True)
        np.save(directory / 'segment200.npy', raw)
        plan_rows.append(dict(scene=scene, physical_room=scene[:9]))
        name = 'predictions_' + scene + '.npz'
        np.savez(pred_dir / name, scene=np.asarray(scene), point_id=ids, pred=pred, branches=np.asarray(evaluator.BRANCHES))
        files[name] = evaluator.sha(pred_dir / name)
        pred_rows.append(dict(scene=scene, n_points=len(ids), path=name, sha256=files[name]))
    plan = root / 'scene_plan.json'
    write(plan, dict(schema_version=1, partition='validation_development', split='val', source_seed=20261106,
                     num_classes=57, num_base=12, data_root=str(data_root.resolve()), scenes=plan_rows,
                     labels_read=False, selection_used_labels=False, selection_used_predictions=False))
    seal = pred_dir / 'prediction_seal.json'
    write(seal, dict(schema_version=1, status='sealed', branches=list(evaluator.BRANCHES),
                     inputs=dict(scene_plan=evaluator.sha(plan)), files=files, scene_predictions=pred_rows))
    protocol = root / 'protocol.md'; protocol.write_text('fixed synthetic protocol', encoding='utf-8')
    return dict(data_root=data_root, pred_dir=pred_dir, plan=plan, seal=seal, protocol=protocol,
                extractor=extractor, pred_rows=pred_rows, ids=ids, raw=raw, pred=pred)


def argv(data, out):
    return ['--prediction-dir', str(data['pred_dir']), '--prediction-seal-sha256', evaluator.sha(data['seal']),
            '--scene-plan', str(data['plan']), '--scene-plan-sha256', evaluator.sha(data['plan']),
            '--data-root', str(data['data_root']), '--extractor', str(FEATURE_IO), '--extractor-sha256', evaluator.sha(FEATURE_IO),
            '--protocol', str(data['protocol']), '--protocol-sha256', evaluator.sha(data['protocol']),
            '--worker-sha256', evaluator.sha(evaluator.__file__), '--out-dir', str(out),
            '--reference-evaluator', str(REFERENCE), '--reference-evaluator-sha256', evaluator.sha(REFERENCE)]


class SparseEvaluatorTests(unittest.TestCase):
    def test_exact_branch_order_and_comparison_indices(self):
        expected = tuple(u + '__' + s for u in ('source', 'CE42_half', 'CE43_half')
                         for s in ('no_graph', 'l1_t1', 'l1_t10', 'l2_t1', 'l2_t10'))
        self.assertEqual(evaluator.BRANCHES, expected)
        for index in range(15):
            comparison = evaluator.comparison_indices(index)
            self.assertEqual(comparison['versus_source'], 0)
            self.assertEqual(comparison['versus_unary_no_graph'], (index // 5) * 5)
            if index % 5 in (2, 4):
                self.assertEqual(comparison['versus_one_hop_same_lambda'], index - 1)
            else:
                self.assertNotIn('versus_one_hop_same_lambda', comparison)
        self.assertEqual(evaluator.comparison_indices(12)['versus_one_hop_same_lambda'], 11)
        self.assertEqual(evaluator.comparison_indices(14)['versus_one_hop_same_lambda'], 13)

    def test_frozen_reference_sha_and_metric_formula(self):
        ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
        self.assertEqual(ref.BRANCHES, evaluator.BRANCHES)
        with self.assertRaisesRegex(ValueError, 'reference evaluator SHA'):
            evaluator.load_reference(REFERENCE, 'f' * 64)
        target = np.asarray([0, 0, 1, 12, 12, 13, -1], np.int32)
        pred = np.asarray([0, 12, 1, 12, 13, 13, 12], np.uint8)
        cm = ref.confusion(pred, target)
        self.assertEqual(cm.shape, (57, 57)); self.assertEqual(cm.sum(), 6)
        self.assertEqual(cm[0, 12], 1)
        metrics = ref.summarize(cm)
        base, novel = (0.5 + 1) / 12, (1 / 3 + .5) / 45
        self.assertAlmostEqual(metrics['base_iou'], 100 * base)
        self.assertAlmostEqual(metrics['novel_iou'], 100 * novel)
        self.assertAlmostEqual(metrics['hm'], 100 * 2 * base * novel / (base + novel))
        self.assertEqual(metrics['present_target_classes'], [0, 1, 12, 13])
        self.assertEqual(metrics['zero_union_classes'], list(range(2, 12)) + list(range(14, 57)))
        self.assertEqual(ref.summarize(np.zeros((57, 57), np.int64))['hm'], 0.)

    def test_full_run_prevalidates_all_predictions_and_reports_every_comparison(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
            data = build(root, ref); out = root / 'evaluation'
            loaded = []
            real_load, real_target = ref.np.load, ref.read_target
            def track(path, *a, **kw):
                if Path(path).parent == data['pred_dir']:
                    loaded.append(Path(path).name)
                return real_load(path, *a, **kw)
            def target(*args):
                self.assertEqual(len(loaded), 12)
                return real_target(*args)
            with mock.patch.object(ref, 'PLAN_SHA', evaluator.sha(data['plan'])), \
                 mock.patch.object(ref, 'DATA_ROOT', str(data['data_root'])), \
                 mock.patch.object(ref, 'read_target', side_effect=target) as accesses, \
                 mock.patch.object(ref.np, 'load', side_effect=track), \
                 mock.patch.object(evaluator, 'load_reference', return_value=ref):
                self.assertEqual(evaluator.main(argv(data, out)), 0)
            self.assertEqual(accesses.call_count, 12)
            summary = ref.read_json(out / 'summary.json'); self.assertTrue(summary['completed'])
            result = ref.read_json(out / 'evaluation.json')
            self.assertEqual(result['branches'], list(evaluator.BRANCHES))
            self.assertEqual(list(result['aggregate']), list(evaluator.BRANCHES))
            self.assertFalse(result['auto_select_branch']); self.assertFalse(result['formal_eligible'])
            self.assertEqual(result['decision'], 'descriptive_only')
            self.assertEqual(len(result['target_identity']), 12)
            self.assertTrue(all(x['sha256_before'] == x['sha256_after'] for x in result['target_identity'].values()))
            one = result['aggregate']['CE42_half__l1_t1']['comparisons']
            self.assertEqual(one['versus_source']['reference_branch'], 'source__no_graph')
            self.assertEqual(one['versus_unary_no_graph']['reference_branch'], 'CE42_half__no_graph')
            self.assertEqual(one['versus_unary_no_graph']['transition']['corrected'], 24)
            ten = result['aggregate']['CE42_half__l1_t10']['comparisons']
            self.assertEqual(ten['versus_one_hop_same_lambda']['reference_branch'], 'CE42_half__l1_t1')
            self.assertEqual(ten['versus_one_hop_same_lambda']['transition']['damaged'], 12)
            scene_comparison = result['per_scene'][ref.SCENES[0]]['branches']['CE43_half__l2_t10']['comparisons']
            self.assertEqual(scene_comparison['versus_one_hop_same_lambda']['reference_branch'], 'CE43_half__l2_t1')
            with np.load(out / 'confusion.npz', allow_pickle=False) as z:
                self.assertEqual(z['confusion'].shape, (15, 57, 57))
                self.assertEqual(z['scene_confusion'].shape, (12, 15, 57, 57))
                self.assertEqual(z['confusion'][1, 0, 12], 12)
                self.assertEqual(z['confusion'][1].sum(), 72)
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                evaluator.main(argv(data, out))
            with self.assertRaisesRegex(ValueError, 'outside prediction and data'):
                evaluator.main(argv(data, data['pred_dir'] / 'evaluation'))
            with self.assertRaisesRegex(ValueError, 'outside prediction and data'):
                evaluator.main(argv(data, data['data_root'] / 'evaluation'))

    def test_prediction_tampering_or_bad_seal_fails_before_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
            data = build(root, ref); plan = ref.read_json(data['plan'])
            bad = data['pred_dir'] / data['pred_rows'][-1]['path']; bad.write_bytes(b'corrupted')
            with mock.patch.object(ref, 'read_target', side_effect=AssertionError('target read')) as access:
                with self.assertRaisesRegex(ValueError, 'sealed file SHA mismatch'):
                    ref.verify_predictions(data['pred_dir'], evaluator.sha(data['seal']), evaluator.sha(data['plan']), plan)
            access.assert_not_called()
            seal = ref.read_json(data['seal']); seal['files'] = {'../escape': 'a' * 64}; write(data['seal'], seal)
            with self.assertRaisesRegex(ValueError, 'unsafe sealed path'):
                ref.verify_predictions(data['pred_dir'], evaluator.sha(data['seal']), evaluator.sha(data['plan']), plan)

    def test_prediction_schema_and_branch_order_required(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
            data = build(root, ref); plan = ref.read_json(data['plan'])
            scene, name = ref.SCENES[0], data['pred_rows'][0]['path']
            def update(pred, branches, ids):
                np.savez(data['pred_dir'] / name, scene=np.asarray(scene), point_id=ids, pred=pred, branches=branches)
                seal = ref.read_json(data['seal']); digest = evaluator.sha(data['pred_dir'] / name)
                seal['files'][name] = digest; seal['scene_predictions'][0]['sha256'] = digest
                write(data['seal'], seal)
            update(data['pred'][:14], np.asarray(evaluator.BRANCHES), data['ids'])
            with self.assertRaisesRegex(ValueError, 'shape/dtype/range'):
                ref.verify_predictions(data['pred_dir'], evaluator.sha(data['seal']), evaluator.sha(data['plan']), plan)
            update(data['pred'], np.asarray(evaluator.BRANCHES)[::-1], data['ids'])
            with self.assertRaisesRegex(ValueError, 'branch order'):
                ref.verify_predictions(data['pred_dir'], evaluator.sha(data['seal']), evaluator.sha(data['plan']), plan)
            update(data['pred'], np.asarray(evaluator.BRANCHES), data['ids'][::-1])
            with self.assertRaisesRegex(ValueError, 'original point rows'):
                ref.verify_predictions(data['pred_dir'], evaluator.sha(data['seal']), evaluator.sha(data['plan']), plan)

    def test_label_read_sha_and_raw_mapping_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
            data = build(root, ref); scene = ref.SCENES[0]
            target, info = ref.read_target(data['data_root'], scene, data['ids'], data['extractor'])
            np.testing.assert_array_equal(target, [0, 0, 1, 12, 12, 13, -1, -1])
            self.assertEqual(info['sha256_before'], info['sha256_after'])
            path = data['data_root'] / 'val' / scene / 'segment200.npy'
            with mock.patch.object(ref, 'sha', side_effect=[evaluator.sha(path), 'b' * 64]):
                with self.assertRaisesRegex(ValueError, 'changed while reading'):
                    ref.read_target(data['data_root'], scene, data['ids'], data['extractor'])
            bad = data['raw'].copy(); bad[0] = 200; np.save(path, bad)
            with self.assertRaisesRegex(ValueError, 'outside'):
                ref.read_target(data['data_root'], scene, data['ids'], data['extractor'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
