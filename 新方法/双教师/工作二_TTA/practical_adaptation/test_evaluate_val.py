"""Six NumPy-only synthetic tests for sealed full-57 validation evaluation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np

spec = importlib.util.spec_from_file_location('_practical_evaluate_val', Path(__file__).with_name('evaluate_val.py'))
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
FEATURE_IO = Path(__file__).resolve().parent.parent / 'joint_inference' / 'feature_io.py'


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def build(root):
    data_root, pred_dir = root / 'data', root / 'predictions'
    pred_dir.mkdir()
    spec = importlib.util.spec_from_file_location('_synthetic_feature_io', FEATURE_IO)
    extractor = importlib.util.module_from_spec(spec); spec.loader.exec_module(extractor)
    # Two base IDs, two novel IDs, one unselected raw class and ignore.
    ids = np.arange(8, dtype=np.int64)
    unused = next(i for i in range(200) if i not in extractor.RAW_CLASS_IDS)
    raw = np.asarray([extractor.RAW_CLASS_IDS[i] for i in (0, 0, 1, 12, 12, 13)] + [unused, -1], np.int32)
    source = np.asarray([0, 0, 1, 13, 12, 0, 7, 8], np.uint8)
    arms = np.stack([source, [0, 12, 1, 12, 12, 13, 7, 8], [0, 0, 1, 13, 12, 0, 7, 8],
                     [0, 0, 1, 12, 12, 13, 7, 8], [0, 12, 1, 12, 12, 13, 7, 8]]).astype(np.uint8)
    files, pred_rows, plan_rows = {}, [], []
    for scene in evaluator.SCENES:
        directory = data_root / 'val' / scene; directory.mkdir(parents=True)
        np.save(directory / 'segment200.npy', raw)
        plan_rows.append(dict(scene=scene, physical_room=scene[:9]))
        name = 'predictions_' + scene + '.npz'
        np.savez(pred_dir / name, scene=np.asarray(scene), point_id=ids, pred=arms, branches=np.asarray(evaluator.BRANCHES))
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
                extractor=extractor, pred_rows=pred_rows, ids=ids, raw=raw, arms=arms)


def argv(data, out):
    return ['--prediction-dir', str(data['pred_dir']), '--prediction-seal-sha256', evaluator.sha(data['seal']),
            '--scene-plan', str(data['plan']), '--scene-plan-sha256', evaluator.sha(data['plan']),
            '--data-root', str(data['data_root']), '--extractor', str(FEATURE_IO), '--extractor-sha256', evaluator.sha(FEATURE_IO),
            '--protocol', str(data['protocol']), '--protocol-sha256', evaluator.sha(data['protocol']),
            '--worker-sha256', evaluator.sha(evaluator.__file__), '--out-dir', str(out)]


class EvaluationTests(unittest.TestCase):
    def test_fixed_extractor_mapping_raw_ids_and_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            data = build(Path(folder)); extractor = evaluator.load_extractor(FEATURE_IO, evaluator.EXTRACTOR_SHA)
            target, info = evaluator.read_target(data['data_root'], evaluator.SCENES[0], data['ids'], extractor)
            np.testing.assert_array_equal(target, [0, 0, 1, 12, 12, 13, -1, -1])
            self.assertEqual(info['sha256_before'], info['sha256_after'])
            path = data['data_root'] / 'val' / evaluator.SCENES[0] / 'segment200.npy'
            invalid = data['raw'].copy(); invalid[0] = 200; np.save(path, invalid)
            with self.assertRaisesRegex(ValueError, 'outside'):
                evaluator.read_target(data['data_root'], evaluator.SCENES[0], data['ids'], extractor)
            np.save(path, data['raw'].astype(np.float32))
            with self.assertRaisesRegex(ValueError, 'dtype/point'):
                evaluator.read_target(data['data_root'], evaluator.SCENES[0], data['ids'], extractor)
            np.save(path, data['raw'][:-1])
            with self.assertRaisesRegex(ValueError, 'dtype/point'):
                evaluator.read_target(data['data_root'], evaluator.SCENES[0], data['ids'], extractor)
            with self.assertRaisesRegex(ValueError, 'extractor SHA'):
                evaluator.load_extractor(FEATURE_IO, 'b' * 64)

    def test_confusion_and_correct_full_class_harmonic(self):
        target = np.asarray([0, 0, 1, 12, 12, 13, -1], np.int32)
        pred = np.asarray([0, 12, 1, 12, 13, 13, 12], np.uint8)
        cm = evaluator.confusion(pred, target)
        self.assertEqual(cm.shape, (57, 57)); self.assertEqual(cm.sum(), 6)
        self.assertEqual(cm[0, 12], 1); self.assertEqual(cm[12, 13], 1)
        result = evaluator.summarize(cm)
        base = (0.5 + 1.) / 12
        novel = (1 / 3 + 0.5) / 45
        self.assertAlmostEqual(result['base_iou'], 100 * base)
        self.assertAlmostEqual(result['novel_iou'], 100 * novel)
        self.assertAlmostEqual(result['hm'], 100 * 2 * base * novel / (base + novel))
        self.assertEqual(result['target'][:2], [2, 1])
        self.assertEqual(result['union'][12:14], [3, 2])
        self.assertEqual(result['present_target_classes'], [0, 1, 12, 13])
        self.assertEqual(result['zero_union_classes'], list(range(2, 12)) + list(range(14, 57)))
        self.assertAlmostEqual(result['present_target_base_iou'], 75.)
        with self.assertRaisesRegex(ValueError, 'target schema'):
            evaluator.confusion(pred, np.asarray([0, 0, 1, 12, 12, 57, -1]))

    def test_zero_union_and_present_class_auxiliary(self):
        cm = evaluator.confusion(np.asarray([0], np.uint8), np.asarray([0], np.int32))
        result = evaluator.summarize(cm)
        self.assertAlmostEqual(result['base_iou'], 100 / 12)
        self.assertEqual(result['novel_iou'], 0.)
        self.assertEqual(result['hm'], 0.)
        self.assertEqual(result['present_target_base_iou'], 100.)
        self.assertIsNone(result['present_target_novel_iou'])
        empty = evaluator.summarize(np.zeros((57, 57), np.int64))
        self.assertIsNone(empty['accuracy']); self.assertEqual(empty['hm'], 0.)
        self.assertEqual(empty['zero_union_classes'], list(range(57)))

    def test_transition_both_group_directions_and_net(self):
        target = np.asarray([0, 1, 12, 13, -1], np.int32)
        source = np.asarray([0, 13, 12, 3, 3], np.uint8)
        pred = np.asarray([12, 1, 4, 13, 13], np.uint8)
        result = evaluator.transition(pred, source, target)
        self.assertEqual(result['corrected'], 2); self.assertEqual(result['damaged'], 2)
        self.assertEqual(result['net_corrected'], 0)
        self.assertEqual(result['base_to_novel'], 2); self.assertEqual(result['novel_to_base'], 2)
        self.assertEqual(result['correct_base_to_novel_damage'], 1)
        self.assertEqual(result['correct_novel_to_base_damage'], 1)
        self.assertEqual(result['novel_to_correct_base'], 1); self.assertEqual(result['base_to_correct_novel'], 1)

    def test_complete_run_verifies_twelve_predictions_before_any_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); data = build(root); out = root / 'evaluation'
            original, load, loaded = evaluator.read_target, evaluator.np.load, []
            def guarded(root, scene, point_id, extractor):
                self.assertEqual(len(loaded), 12)
                return original(root, scene, point_id, extractor)
            def track(path, *args, **kwargs):
                if Path(path).parent == data['pred_dir']:
                    loaded.append(Path(path).name)
                return load(path, *args, **kwargs)
            with mock.patch.object(evaluator, 'PLAN_SHA', evaluator.sha(data['plan'])), \
                 mock.patch.object(evaluator, 'DATA_ROOT', str(data['data_root'])), \
                 mock.patch.object(evaluator, 'read_target', side_effect=guarded) as target_calls, \
                 mock.patch.object(evaluator.np, 'load', side_effect=track):
                self.assertEqual(evaluator.main(argv(data, out)), 0)
            self.assertEqual(target_calls.call_count, 12)
            summary = evaluator.read_json(out / 'summary.json'); self.assertTrue(summary['completed'])
            result = evaluator.read_json(out / 'evaluation.json')
            self.assertEqual(result['decision'], 'descriptive_only'); self.assertFalse(result['auto_select_branch'])
            self.assertEqual(list(result['aggregate']), list(evaluator.BRANCHES))
            self.assertEqual(len(result['target_identity']), 12)
            self.assertTrue(all(x['sha256_before'] == x['sha256_after'] for x in result['target_identity'].values()))
            self.assertEqual(result['aggregate']['CE42_half']['versus_source']['correct_base_to_novel_damage'], 12)
            with np.load(out / 'confusion.npz', allow_pickle=False) as z:
                self.assertEqual(z['confusion'].shape, (5, 57, 57))
                self.assertEqual(z['scene_confusion'].shape, (12, 5, 57, 57))
                self.assertEqual(z['confusion'][1, 0, 12], 12); self.assertEqual(z['confusion'][1].sum(), 72)
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                evaluator.main(argv(data, out))
            with self.assertRaisesRegex(ValueError, 'outside prediction and data'):
                evaluator.main(argv(data, data['pred_dir'] / 'evaluation'))
            with self.assertRaisesRegex(ValueError, 'outside prediction and data'):
                evaluator.main(argv(data, data['data_root'] / 'evaluation'))

    def test_bad_seal_scene_prediction_or_target_change_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); data = build(root)
            plan = evaluator.read_json(data['plan'])
            bad = data['pred_dir'] / data['pred_rows'][-1]['path']; bad.write_bytes(b'corrupted')
            with mock.patch.object(evaluator, 'read_target', side_effect=AssertionError('target read')) as access:
                with self.assertRaisesRegex(ValueError, 'sealed file SHA mismatch'):
                    evaluator.verify_predictions(data['pred_dir'], evaluator.sha(data['seal']), evaluator.sha(data['plan']), plan)
            access.assert_not_called()
            seal = evaluator.read_json(data['seal']); seal['files'] = {'../escape': 'a' * 64}
            write(data['seal'], seal)
            with self.assertRaisesRegex(ValueError, 'unsafe sealed path'):
                evaluator.verify_predictions(data['pred_dir'], evaluator.sha(data['seal']), evaluator.sha(data['plan']), plan)
            path = data['data_root'] / 'val' / evaluator.SCENES[0] / 'segment200.npy'
            actual_sha = evaluator.sha
            def altered(path_arg):
                return 'b' * 64 if Path(path_arg) == path else actual_sha(path_arg)
            with mock.patch.object(evaluator, 'sha', side_effect=[actual_sha(path), 'b' * 64]):
                with self.assertRaisesRegex(ValueError, 'changed while reading'):
                    evaluator.read_target(data['data_root'], evaluator.SCENES[0], data['ids'], data['extractor'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
