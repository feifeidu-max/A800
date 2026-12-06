"""NumPy-only synthetic tests for sealed base-only development evaluation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np

spec = importlib.util.spec_from_file_location('_practical_evaluate_dev', Path(__file__).with_name('evaluate_dev.py'))
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def build(root):
    dev, pred_dir = root / 'old_dev', root / 'new_predictions'
    (dev / 'evaluator').mkdir(parents=True)
    pred_dir.mkdir()
    identity = 'a' * 64
    rows, commits, pred_rows, files = [], {}, [], {}
    ids = np.arange(8, dtype=np.int64)
    target = np.asarray([0, 0, 1, 1, 2, 2, -1, -1], np.int32)
    source = np.asarray([0, 0, 1, 13, 2, 1, 7, 8], np.uint8)
    arms = np.stack([source, [0, 12, 1, 1, 2, 2, 7, 8], [0, 0, 1, 13, 2, 1, 7, 8],
                     [0, 0, 1, 1, 2, 2, 7, 8], [0, 12, 1, 1, 2, 2, 7, 8]]).astype(np.uint8)
    for scene in evaluator.SCENES:
        directory = dev / 'scenes' / scene; directory.mkdir(parents=True)
        query = directory / 'query.npz'; np.savez(query, point_id=ids)
        target_path = dev / 'evaluator' / ('targets_' + scene + '.npz')
        np.savez(target_path, point_id=ids, target=target)
        commit_path = directory / 'commit.json'
        write(commit_path, dict(status='committed', scene=scene, identity_sha256=identity, n_points=len(ids),
             files={'query.npz': evaluator.sha(query)},
             evaluator_files={'evaluator/targets_' + scene + '.npz': evaluator.sha(target_path)}))
        commits[scene] = evaluator.sha(commit_path)
        rows.append(dict(scene=scene, n_points=len(ids), query_path=str(query.resolve()), query_sha256=evaluator.sha(query),
                         commit_path=str(commit_path.resolve()), commit_sha256=commits[scene],
                         target_path=str(target_path.resolve()), target_sha256=evaluator.sha(target_path)))
        name = 'predictions_' + scene + '.npz'
        np.savez(pred_dir / name, scene=np.asarray(scene), point_id=ids, pred=arms, branches=np.asarray(evaluator.BRANCHES))
        files[name] = evaluator.sha(pred_dir / name)
        pred_rows.append(dict(scene=scene, n_points=len(ids), path=name, sha256=files[name]))
    run = dev / 'run.json'
    write(run, dict(status='completed', identity_sha256=identity, scene_commit_sha256=commits,
                    identity=dict(partition='development', split='train', seed=20261106)))
    manifest = root / 'query_manifest.json'
    write(manifest, dict(schema_version=1, partition='development', split='train', num_classes=57, num_base=12,
                         source_seed=20261106, dev_root=str(dev.resolve()), dev_run_sha256=evaluator.sha(run),
                         dev_identity_sha256=identity, scenes=rows))
    seal = pred_dir / 'prediction_seal.json'
    write(seal, dict(schema_version=1, status='sealed', branches=list(evaluator.BRANCHES),
                     inputs=dict(query_manifest=evaluator.sha(manifest)), files=files, scene_predictions=pred_rows))
    protocol = root / 'protocol.md'; protocol.write_text('fixed synthetic protocol', encoding='utf-8')
    return dict(dev=dev, pred_dir=pred_dir, manifest=manifest, seal=seal, protocol=protocol,
                pred_rows=pred_rows, rows=rows, ids=ids, target=target, arms=arms)


def argv(data, out):
    return ['--prediction-dir', str(data['pred_dir']), '--prediction-seal-sha256', evaluator.sha(data['seal']),
            '--query-manifest', str(data['manifest']), '--query-manifest-sha256', evaluator.sha(data['manifest']),
            '--protocol', str(data['protocol']), '--protocol-sha256', evaluator.sha(data['protocol']),
            '--worker-sha256', evaluator.sha(evaluator.__file__), '--out-dir', str(out)]


class EvaluationTests(unittest.TestCase):
    def test_confusion_all_57_columns_and_ignore(self):
        target = np.asarray([0, 0, 1, 1, -1], np.int32)
        pred = np.asarray([0, 12, 1, 0, 1], np.uint8)
        cm = evaluator.confusion(pred, target)
        self.assertEqual(cm.shape, (57, 57))
        self.assertEqual(int(cm[0, 12]), 1)
        self.assertEqual(int(cm.sum()), 4)
        result = evaluator.summarize(cm)
        self.assertEqual(result['target'][:2], [2, 2])
        self.assertEqual(result['union'][:2], [3, 2])
        self.assertAlmostEqual(result['iou'][0], 100 / 3)
        self.assertAlmostEqual(result['iou'][1], 50.)
        self.assertEqual(result['base_target_accuracy'], 50.)
        self.assertNotIn('novel', result)
        self.assertNotIn('hm', result)
        with self.assertRaisesRegex(ValueError, 'base-only'):
            evaluator.confusion(pred, np.asarray([0, 0, 1, 12, -1]))
        with self.assertRaisesRegex(ValueError, 'prediction class range'):
            evaluator.confusion(np.asarray([0, 1, 2, 57, 0]), target)

    def test_zero_union_and_present_target_are_disclosed(self):
        cm = evaluator.confusion(np.asarray([1, 2]), np.asarray([0, 0]))
        result = evaluator.summarize(cm)
        self.assertEqual(result['present_target_classes'], [0])
        self.assertEqual(result['zero_union_classes'], list(range(3, 12)))
        self.assertEqual(result['base_macro_iou'], 0.)
        self.assertEqual(result['base_present_target_macro_iou'], 0.)
        empty = evaluator.summarize(np.zeros((57, 57), np.int64))
        self.assertIsNone(empty['base_target_accuracy'])
        self.assertIsNone(empty['base_present_target_macro_iou'])
        self.assertEqual(empty['base_macro_iou'], 0.)
        self.assertEqual(empty['zero_union_classes'], list(range(12)))

    def test_transition_correct_base_to_novel_and_net(self):
        target = np.asarray([0, 1, 2, 2, -1], np.int32)
        source = np.asarray([0, 13, 2, 4, 4], np.uint8)
        pred = np.asarray([12, 1, 2, 2, 4], np.uint8)
        delta = evaluator.transition(pred, source, target)
        self.assertEqual(delta['corrected'], 2)
        self.assertEqual(delta['damaged'], 1)
        self.assertEqual(delta['net_corrected'], 1)
        self.assertEqual(delta['correct_base_to_novel_damage'], 1)
        self.assertEqual(delta['novel_to_correct_base'], 1)
        self.assertEqual(delta['evaluated_base_points'], 4)

    def test_complete_synthetic_run_loads_all_predictions_before_any_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); data = build(root); out = root / 'evaluation'
            original = evaluator.read_target
            calls = []
            def guarded(row, point_id):
                calls.append(row['scene'])
                self.assertEqual(len(loaded), 7)
                return original(row, point_id)
            load = evaluator.np.load
            loaded = []
            def track(path, *a, **kw):
                if Path(path).parent == data['pred_dir']:
                    loaded.append(Path(path).name)
                return load(path, *a, **kw)
            with mock.patch.object(evaluator, 'read_target', side_effect=guarded), mock.patch.object(evaluator.np, 'load', side_effect=track):
                self.assertEqual(evaluator.main(argv(data, out)), 0)
            self.assertEqual(calls, list(evaluator.SCENES))
            summary = evaluator.read_json(out / 'summary.json')
            self.assertTrue(summary['completed'])
            self.assertEqual(summary['decision'], 'descriptive_only')
            self.assertFalse(summary['blocks_later_validation'])
            result = evaluator.read_json(out / 'evaluation.json')
            self.assertEqual(list(result['aggregate']), list(evaluator.BRANCHES))
            self.assertFalse(result['auto_select_branch'])
            self.assertTrue(result['predictions_fully_sealed_before_target_read'])
            self.assertEqual(result['aggregate']['CE42_half']['versus_source']['correct_base_to_novel_damage'], 7)
            self.assertEqual(result['aggregate']['CE42_half']['versus_source']['net_corrected'], 7)
            with np.load(out / 'confusion.npz', allow_pickle=False) as z:
                self.assertEqual(z['confusion'].shape, (5, 57, 57))
                self.assertEqual(z['scene_confusion'].shape, (7, 5, 57, 57))
                self.assertEqual(z['confusion'][1, 0, 12], 7)
                self.assertEqual(z['confusion'][1].sum(), 42)
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                evaluator.main(argv(data, out))
            with self.assertRaisesRegex(ValueError, 'outside prediction'):
                evaluator.main(argv(data, data['pred_dir'] / 'evaluation'))

    def test_missing_changed_or_unsealed_prediction_fails_before_target_read(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); data = build(root)
            manifest = evaluator.validate_manifest(data['manifest'], evaluator.sha(data['manifest']))
            bad = data['pred_dir'] / data['pred_rows'][-1]['path']
            bad.write_bytes(b'corrupted prediction')
            with mock.patch.object(evaluator, 'read_target', side_effect=AssertionError('target read')) as access:
                with self.assertRaisesRegex(ValueError, 'sealed file SHA mismatch'):
                    evaluator.verify_predictions(data['pred_dir'], evaluator.sha(data['seal']), evaluator.sha(data['manifest']), manifest)
            access.assert_not_called()
            seal = evaluator.read_json(data['seal']); seal['files']['../escape'] = 'a' * 64
            write(data['seal'], seal)
            with self.assertRaisesRegex(ValueError, 'unsafe sealed path|sealed file SHA mismatch'):
                evaluator.verify_predictions(data['pred_dir'], evaluator.sha(data['seal']), evaluator.sha(data['manifest']), manifest)

    def test_target_provenance_alignment_and_invalid_base_labels_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); data = build(root)
            row = data['rows'][0]
            target_path = Path(row['target_path'])
            np.savez(target_path, point_id=data['ids'][::-1], target=data['target'])
            row['target_sha256'] = evaluator.sha(target_path)
            with self.assertRaisesRegex(ValueError, 'original row mismatch'):
                evaluator.read_target(row, data['ids'])
            bad_target = data['target'].copy(); bad_target[0] = 12
            np.savez(target_path, point_id=data['ids'], target=bad_target)
            row['target_sha256'] = evaluator.sha(target_path)
            with self.assertRaisesRegex(ValueError, 'non-base'):
                evaluator.read_target(row, data['ids'])
            bad_manifest = evaluator.read_json(data['manifest'])
            bad_manifest['scenes'][0]['target_sha256'] = 'b' * 64
            write(data['manifest'], bad_manifest)
            with self.assertRaisesRegex(ValueError, 'historical target SHA mismatch'):
                evaluator.validate_manifest(data['manifest'], evaluator.sha(data['manifest']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
