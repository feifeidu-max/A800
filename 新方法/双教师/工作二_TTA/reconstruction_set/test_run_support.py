"""N17-B synthetic boundary tests; NumPy only, no torch/data/GPU access."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

spec = importlib.util.spec_from_file_location('_n17_runner_tests', Path(__file__).with_name('run_support.py'))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def test_split_seal_precedes_masked_labels_and_authorization(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            labels = (np.arange(runner.N) % 57).astype(np.int64)
            room = np.full(runner.N, 'train_room')
            room[[0, 1, 300, 5000, 7134]] = 'held_room'
            labels[room == 'held_room'] = -999999
            bank = root / 'synthetic_bank.npz'
            np.savez_compressed(bank, label=labels)
            source = dict(scene=room.copy(), point_id=np.arange(runner.N))
            meta = dict(allowed_labels_by_scene={'train_room': list(range(57)), 'held_room': []})
            original = runner.labels_at
            def guarded(path, mask):
                runner.check_seal(root / 'folds/fold000', 'split_seal.json')
                np.testing.assert_array_equal(mask, room != 'held_room')
                return original(path, mask)
            with mock.patch.object(runner, 'labels_at', side_effect=guarded) as access:
                directory, train, held, actual = runner.prepare_fold(bank, root, source, room, 'held_room', 0, meta)
            self.assertEqual(access.call_count, 1)
            np.testing.assert_array_equal(actual, labels[train])
            self.assertTrue(np.all(labels[held] == -999999))
            with self.assertRaisesRegex(ValueError, 'invalid authorized'):
                original(bank, np.ones(runner.N, bool))
            with self.assertRaisesRegex(ValueError, 'unauthorized'):
                runner.authorize(actual, source['scene'][train], dict(allowed_labels_by_scene={'train_room': [0]}))

    def test_control_identity_whitelist_and_source_exact_fusion(self):
        with tempfile.TemporaryDirectory() as folder:
            n = 6
            p0 = np.zeros((n, 57), np.float32)
            p0[:, 0], p0[:, 1] = np.float32(.2), np.float32(.8)
            source = dict(prob=p0, row_index=np.arange(n), scene=np.asarray(['scan_a'] * 3 + ['scan_b'] * 3),
                          point_id=np.arange(n), coord=np.zeros((n, 3), np.float32))
            room = np.asarray(['a'] * 3 + ['b'] * 3)
            prob = np.broadcast_to(p0.astype(np.float64), (2, 5, n, 57)).copy()
            values = {key: value for key, value in source.items() if key != 'prob'}
            values.update(prob=prob, pred=prob.argmax(3), branches=np.asarray(
                ['source', 'unconstrained', 'random_null', 'base_KL', 'base_null']),
                residual_feature_seed=np.asarray([42, 43]), room=room, fold_room=np.asarray(['a', 'b']),
                fold_id=np.asarray([0] * 3 + [1] * 3), coverage=np.ones(n, np.int64),
                label=np.full(n, -999999), evaluation_label=np.full(n, -999999))
            path = Path(folder) / 'controls.npz'
            np.savez(path, **values)
            original = np.load
            class Guard:
                def __init__(self, *args, **kwargs):
                    self.archive = original(*args, **kwargs)
                    self.files = self.archive.files
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    self.archive.close()
                def __getitem__(self, key):
                    if 'label' in key:
                        raise AssertionError('forbidden control label access')
                    return self.archive[key]
            with mock.patch.object(runner.np, 'load', side_effect=Guard):
                controls = runner.control_predictions(path, source, room)
            np.testing.assert_array_equal(controls, prob[:, 1])
            score = np.zeros((9, n, 57), np.float64)
            fused = p0.astype(np.float64) / p0.astype(np.float64).sum(1, keepdims=True)
            predicted = dict(prob=np.concatenate((p0.astype(np.float64)[None], np.broadcast_to(fused, (9, n, 57)))),
                             score=score, error=-score, pure_prob=np.full_like(score, 1 / 57),
                             source_prob=p0.copy(), branches=np.asarray(runner.BRANCHES[:10]))
            runner.check_prediction(predicted, p0, 1.)
            predicted['prob'][0, 0, 0] = np.nextafter(predicted['prob'][0, 0, 0], 1.)
            with self.assertRaisesRegex(ValueError, 'promotion changed'):
                runner.check_prediction(predicted, p0, 1.)
            values['fold_id'][0] = 1
            np.savez(path, **values)
            with self.assertRaisesRegex(ValueError, 'rooms/folds'):
                runner.control_predictions(path, source, room)
            values['fold_id'][0] = 0
            values['prob'][0, 0, 0, 0] = np.nextafter(values['prob'][0, 0, 0, 0], 1.)
            np.savez(path, **values)
            with self.assertRaisesRegex(ValueError, 'original p0'):
                runner.control_predictions(path, source, room)

    def test_A_identity_seal_and_cost_gate_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(baseline_dir=str(root), operators_sha256='operator', evaluator_sha256='eval',
                                   protocol_sha256='protocol', worker_sha256='worker')
            runner.write(root / 'cost.json', dict(stats_seconds=.5, fit_models_seconds=2., prediction_seconds=.1))
            seal = dict(status='sealed', held_labels_interpreted=False, branch_count=10,
                        inputs=runner.expected_identity(args), files={'cost.json': runner.sha(root / 'cost.json')})
            runner.write(root / 'snapshot_seal.json', seal)
            args.baseline_seal_sha256 = runner.sha(root / 'snapshot_seal.json')
            summary = dict(completed=True, engineering_passed=True, method_success=False, decision='engineering_only',
                           held_labels_interpreted=False, held_rows=16, branch_count=10,
                           snapshot_seal_sha256=args.baseline_seal_sha256)
            runner.write(root / 'summary.json', summary)
            args.baseline_summary_sha256 = runner.sha(root / 'summary.json')
            self.assertLess(runner.verify_baseline(args)['projected_compute_seconds'], 1800)
            runner.write(root / 'cost.json', dict(stats_seconds=20., fit_models_seconds=20., prediction_seconds=.1))
            with self.assertRaisesRegex(ValueError, 'sealed file changed'):
                runner.verify_baseline(args)
            seal['files']['cost.json'] = runner.sha(root / 'cost.json')
            runner.write(root / 'snapshot_seal.json', seal)
            args.baseline_seal_sha256 = runner.sha(root / 'snapshot_seal.json')
            summary['snapshot_seal_sha256'] = args.baseline_seal_sha256
            runner.write(root / 'summary.json', summary)
            args.baseline_summary_sha256 = runner.sha(root / 'summary.json')
            with self.assertRaisesRegex(ValueError, 'exceeds fixed1800'):
                runner.verify_baseline(args)
            runner.write(root / 'snapshot_seal.json', dict(status='sealed', files={'../escape': 'bad'}))
            with self.assertRaisesRegex(ValueError, 'unsafe seal'):
                runner.check_seal(root, 'snapshot_seal.json')

    def test_matrix_slice_deduplication_lossless_roundtrip_and_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            store = runner.ArrayStore(root)
            first, second = root / 'fold000', root / 'fold001'
            first.mkdir()
            second.mkdir()
            a = np.eye(4, dtype=np.float64)
            b, c = a * 2, a * 3
            one = dict(cov=np.stack([a, b]), shared_cov=a, tau=np.asarray(1.),
                       device='cuda:0', rows=np.asarray([4, 8]), name=np.asarray(['a', 'b']))
            two = dict(one, cov=np.stack([a, c]))
            store.bundle(first, 'models', one)
            store.bundle(second, 'stats', two)
            self.assertEqual(len(store.objects), 3)
            receipt = runner.read(second / 'stats_ref.json')
            self.assertEqual(receipt['arrays']['cov']['axis'], 0)
            for location, expected in (('fold000/models_ref.json', one), ('fold001/stats_ref.json', two)):
                actual = runner.load_bundle(root, location)
                for key, value in expected.items():
                    np.testing.assert_array_equal(actual[key], value)
            target = root / receipt['arrays']['cov']['objects'][0]['path']
            with target.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'matrix object changed'):
                runner.load_bundle(root, 'fold001/stats_ref.json')

    def test_scientific_stop_rc0_primary_error_and_single_timer_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parser_args = {action.dest: 'unused' for action in runner.parser()._actions if action.required}
            parser_args['out_dir'] = str(root / 'stopped')
            with mock.patch.object(runner, 'parser') as cli, mock.patch.object(runner, 'execute', return_value=dict(
                    decision='stop', support_probe_passed=False)):
                cli.return_value.parse_args.return_value = SimpleNamespace(**parser_args)
                self.assertEqual(runner.main([]), 0)
            summary = json.loads((root / 'stopped/summary.json').read_text())
            self.assertTrue(summary['completed'])
            self.assertTrue(summary['engineering_passed'])
            self.assertEqual(summary['decision'], 'stop')
            self.assertFalse(summary['method_success'])
            self.assertFalse(summary['formal_eligible'])
            failed = root / 'failed'
            failed.mkdir()
            terminal = runner.Terminal(failed)
            terminal.secondary.append('cleanup issue')
            terminal.finish({}, ValueError('primary'))
            result = runner.read(failed / 'summary.json')
            self.assertEqual(result['primary_error']['message'], 'primary')
            self.assertEqual(result['secondary_errors'], ['cleanup issue'])
            with mock.patch('_thread.interrupt_main') as interrupt:
                terminal = runner.Terminal(failed)
                terminal.expire()
                self.assertTrue(terminal.expired.is_set())
                interrupt.assert_called_once_with()
                with self.assertRaises(TimeoutError):
                    terminal.check()


if __name__ == '__main__':
    unittest.main(verbosity=2)
