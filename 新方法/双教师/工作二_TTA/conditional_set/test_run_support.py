"""Eight-test suite runner portion: synthetic NumPy/mock only, no torch training or data."""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

spec = importlib.util.spec_from_file_location('_n18_runner_tests', Path(__file__).with_name('run_support.py'))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def synthetic_prepared():
    labels = np.concatenate((np.arange(57), np.arange(1, 57), np.arange(1, 57))).astype(np.int64)
    rooms = np.asarray(['a'] * 57 + ['b'] * 56 + ['c'] * 56)
    rows = np.arange(len(labels), dtype=np.int64) * 2
    feat = np.sin(np.arange(len(labels) * 256).reshape(-1, 256) / 33.).astype(np.float64)
    p0 = np.full((len(labels), 57), 1 / 57, np.float32)
    qi = np.flatnonzero(rooms != 'a')
    ci = np.r_[np.flatnonzero(rooms != 'b'), np.flatnonzero(rooms != 'c')]
    data = dict(feat=feat.copy(), p0=p0.copy(), label=labels.copy(), room=rooms.copy(), row=rows.copy(),
                mu=feat.mean(0), s=np.asarray(np.sqrt(np.mean((feat - feat.mean(0)) ** 2))),
                token_mean=feat.copy(), token_label=labels.copy(), token_room=rooms.copy(),
                token_member_rows=rows.copy(), token_member_offsets=np.arange(len(rows) + 1), token_min_row=rows.copy(),
                room_names=np.asarray(['a', 'b', 'c']), class_room_count=np.r_[1, np.full(56, 3)],
                eligible_room_index=np.asarray([1, 2]), excluded_room_index=np.asarray([0]),
                eligible_classes=np.arange(1, 57), query_weight=np.where(rooms == 'a', 0., 1 / 112),
                query_index=qi, query_offsets=np.asarray([0, 56, 112]),
                context_token_index=ci, context_token_offsets=np.asarray([0, 113, 226]))
    return data, feat, p0, labels, rooms, rows


class RunnerTests(unittest.TestCase):
    def test_split_seal_before_train_mask_and_authorization(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            labels = (np.arange(runner.N) % 57).astype(np.int64)
            rooms = np.full(runner.N, 'train_room')
            rooms[[0, 2, 300, 5000, 7134]] = 'held_room'
            labels[rooms == 'held_room'] = -999999
            path = root / 'synthetic_bank.npz'
            np.savez_compressed(path, label=labels)
            source = dict(scene=rooms.copy(), point_id=np.arange(runner.N))
            meta = dict(allowed_labels_by_scene={'train_room': list(range(57)), 'held_room': []})
            original = runner.labels_at
            def guarded(bank, mask):
                runner.check_seal(root / 'folds/fold000', 'split_seal.json')
                np.testing.assert_array_equal(mask, rooms != 'held_room')
                return original(bank, mask)
            with mock.patch.object(runner, 'labels_at', side_effect=guarded) as access:
                _, train, held, actual = runner.prepare_outer(path, root, source, rooms, 'held_room', 0, meta)
            access.assert_called_once()
            np.testing.assert_array_equal(actual, labels[train])
            self.assertTrue(np.all(labels[held] == -999999))
            with self.assertRaisesRegex(ValueError, 'invalid authorized'):
                original(path, np.ones(runner.N, bool))
            with self.assertRaisesRegex(ValueError, 'unauthorized'):
                runner.authorize(actual, source['scene'][train], dict(allowed_labels_by_scene={'train_room': [0]}))

    def test_eligible_whole_room_evidence_and_shared_state_schedule(self):
        data, feat, p0, labels, rooms, rows = synthetic_prepared()
        evidence = runner.check_prepared(data, feat, p0, labels, rooms, rows)
        np.testing.assert_array_equal(evidence['excluded_rooms'], ['a'])
        np.testing.assert_array_equal(evidence['supervised_classes'], np.arange(1, 57))
        self.assertEqual(data['query_weight'][0], 0.)
        self.assertIn(0, data['context_token_index'])
        shared = runner.fingerprint(data, runner.SHARED_KEYS)
        for branch in runner.ARMS:
            state = {key: np.asarray(data[key]).copy() for key in runner.SHARED_KEYS}
            state.update(E=np.zeros((256, 16)), WQ=np.eye(16), WK=np.eye(16), WV=np.eye(16),
                         alpha=np.asarray(.1), beta=np.asarray(np.log(2.)), branch=branch, seed=42, device='cuda:0')
            schedule = runner.expected_schedule(data, 42)
            trace = []
            for step in range(257):
                ordinal = int(schedule[min(step, 255)])
                trace.append(dict(step=step, room_ordinal=ordinal, room=str(data['room_names'][ordinal]),
                                  loss=1., ce=1., reg=0., maxgrad=0., grad_norm=0.,
                                  alpha=0. if step == 0 else .1, beta=float(np.log(2.))))
            fit = dict(state=state, trace=trace, episode_schedule=schedule,
                       diagnostics=dict(updates=256, nominal_parameters=4866,
                                        inactive_beta=branch in ('label_blind', 'pair_only')))
            runner.check_fit(fit, data, branch, 42, shared)
            state['s'] = state['s'] * 2
            with self.assertRaisesRegex(ValueError, 'scaler/token'):
                runner.check_fit(fit, data, branch, 42, shared)
            state['s'] = np.asarray(data['s']).copy()
            fit['episode_schedule'] = np.roll(schedule, 1)
            with self.assertRaisesRegex(ValueError, 'schedule'):
                runner.check_fit(fit, data, branch, 42, shared)
        bad = dict(data, eligible_room_index=np.asarray([0, 1, 2]))
        with self.assertRaisesRegex(ValueError, 'eligible whole-room'):
            runner.check_prepared(bad, feat, p0, labels, rooms, rows)
        bad = dict(data, context_token_index=data['context_token_index'].copy())
        bad['context_token_index'][0] = 57
        with self.assertRaisesRegex(ValueError, 'context whole-room'):
            runner.check_prepared(bad, feat, p0, labels, rooms, rows)
        bad = dict(data, query_weight=data['query_weight'].copy())
        bad['query_weight'][0] = 1e-3
        with self.assertRaisesRegex(ValueError, 'weight formula'):
            runner.check_prepared(bad, feat, p0, labels, rooms, rows)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'state.npz'
            runner.save(path, state)
            with np.load(path, allow_pickle=False) as archive:
                for key, value in state.items():
                    np.testing.assert_array_equal(archive[key], value)

    def test_N16_identity_whitelist_and_source_zero_anchor(self):
        with tempfile.TemporaryDirectory() as folder:
            n = 6
            p0 = np.zeros((n, 57), np.float32)
            p0[:, 0], p0[:, 1] = np.float32(.2), np.float32(.8)
            source = dict(prob=p0, row_index=np.arange(n), scene=np.asarray(['sa'] * 3 + ['sb'] * 3),
                          point_id=np.arange(n), coord=np.zeros((n, 3), np.float32))
            rooms = np.asarray(['a'] * 3 + ['b'] * 3)
            prob = np.broadcast_to(p0.astype(np.float64), (2, 5, n, 57)).copy()
            values = {key: value for key, value in source.items() if key != 'prob'}
            values.update(prob=prob, pred=prob.argmax(3), branches=np.asarray(
                ['source', 'unconstrained', 'random_null', 'base_KL', 'base_null']), residual_feature_seed=np.asarray([42, 43]),
                room=rooms, fold_room=np.asarray(['a', 'b']), fold_id=np.asarray([0] * 3 + [1] * 3),
                coverage=np.ones(n, np.int64), label=np.full(n, -999999), evaluation_label=np.full(n, -999999))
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
                controls = runner.control_predictions(path, source, rooms)
            np.testing.assert_array_equal(controls, prob[:, 1])
            prediction = dict(prob=p0.copy(), score=np.zeros((n, 57), np.float64), source_prob=p0.copy(),
                              source64=p0.astype(np.float64), alpha_zero_copy_exact=True, branch='relation_main')
            state = dict(alpha=np.asarray(0.), branch='relation_main')
            runner.check_prediction(prediction, p0, state)
            prediction['prob'][0, 0] = np.nextafter(prediction['prob'][0, 0], np.float32(1.))
            with self.assertRaisesRegex(ValueError, 'alpha-zero'):
                runner.check_prediction(prediction, p0, state)
            state['alpha'] = np.asarray(.2)
            prediction['alpha_zero_copy_exact'] = False
            prediction['prob'] = p0.astype(np.float64) / p0.astype(np.float64).sum(1, keepdims=True)
            runner.check_prediction(prediction, p0, state)
            values['fold_id'][0] = 1
            np.savez(path, **values)
            with self.assertRaisesRegex(ValueError, 'rooms/folds'):
                runner.control_predictions(path, source, rooms)
            values['fold_id'][0] = 0
            values['prob'][0, 0, 0, 0] = np.nextafter(values['prob'][0, 0, 0, 0], 1.)
            np.savez(path, **values)
            with self.assertRaisesRegex(ValueError, 'original p0'):
                runner.control_predictions(path, source, rooms)

    def test_A_snapshot_cost_gate_and_tamper_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(baseline_dir=str(root), operators_sha256='operator', evaluator_sha256='eval',
                                   protocol_sha256='protocol', worker_sha256='worker')
            runner.write(root / 'cost.json', dict(fit_total_seconds=20.))
            seal = dict(status='sealed', held_labels_interpreted=False, held_evaluation=False, fit_count=8,
                        inputs=runner.expected_identity(args), files={'cost.json': runner.sha(root / 'cost.json')})
            runner.write(root / 'snapshot_seal.json', seal)
            args.baseline_seal_sha256 = runner.sha(root / 'snapshot_seal.json')
            summary = dict(completed=True, engineering_passed=True, method_success=False, decision='engineering_only',
                           held_labels_interpreted=False, held_evaluation=False, fit_count=8,
                           snapshot_seal_sha256=args.baseline_seal_sha256)
            runner.write(root / 'summary.json', summary)
            args.baseline_summary_sha256 = runner.sha(root / 'summary.json')
            self.assertEqual(runner.verify_baseline(args)['projected_fit_seconds'], 3820.)
            runner.write(root / 'cost.json', dict(fit_total_seconds=40.))
            with self.assertRaisesRegex(ValueError, 'sealed file changed'):
                runner.verify_baseline(args)
            seal['files']['cost.json'] = runner.sha(root / 'cost.json')
            runner.write(root / 'snapshot_seal.json', seal)
            args.baseline_seal_sha256 = runner.sha(root / 'snapshot_seal.json')
            summary['snapshot_seal_sha256'] = args.baseline_seal_sha256
            runner.write(root / 'summary.json', summary)
            args.baseline_summary_sha256 = runner.sha(root / 'summary.json')
            with self.assertRaisesRegex(ValueError, 'exceeds fixed7200'):
                runner.verify_baseline(args)
            runner.write(root / 'snapshot_seal.json', dict(status='sealed', files={'../escape': 'bad'}))
            with self.assertRaisesRegex(ValueError, 'unsafe seal'):
                runner.check_seal(root, 'snapshot_seal.json')

    def test_full_prediction_seal_precedes_eval_labels_and_scientific_stop_rc0(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = root / 'baseline'
            baseline.mkdir()
            runner.write(baseline / 'summary.json', {})
            runner.write(baseline / 'snapshot_seal.json', {})
            labels = np.repeat(np.arange(57, dtype=np.int64), 2)
            n = len(labels)
            rooms = np.tile(np.asarray(['a', 'b']), 57)
            source = dict(row_index=np.arange(n), scene=rooms.copy(), point_id=np.arange(n),
                          coord=np.zeros((n, 3), np.float32), feat=np.zeros((n, 256), np.float32),
                          prob=np.full((n, 57), 1 / 57, np.float32))
            args = SimpleNamespace(**{action.dest: 'unused' for action in runner.parser()._actions if action.required})
            args.out_dir, args.baseline_dir = str(root / 'run'), str(baseline)
            args.baseline_summary_sha256 = runner.sha(baseline / 'summary.json')
            args.baseline_seal_sha256 = runner.sha(baseline / 'snapshot_seal.json')
            evaluator = SimpleNamespace(BRANCHES=runner.BRANCHES, evaluate=mock.Mock(return_value=dict(decision='stop')))
            op = SimpleNamespace(BRANCHES=runner.ARMS)
            cuda = SimpleNamespace(max_memory_allocated=lambda _: 0, max_memory_reserved=lambda _: 0)
            torch = SimpleNamespace(cuda=cuda)
            def fake_folds(args, out, terminal, source, room, meta, op, controls, torch):
                self.assertFalse((out / 'prediction_seal.json').exists())
                prob = np.broadcast_to(source['prob'].astype(np.float64), (2, 7, n, 57)).copy()
                runner.save(out / 'predictions.npz', dict(prob=prob, pred=prob.argmax(3),
                            branches=np.asarray(runner.BRANCHES), room=room))
                return dict(fit_count=1528)
            def evaluate_labels(path, mask):
                runner.check_seal(Path(args.out_dir), 'prediction_seal.json')
                self.assertTrue(np.all(mask))
                self.assertEqual(mask.shape, (n,))
                return labels
            meta = dict(allowed_labels_by_scene={'a': list(range(57)), 'b': list(range(57))})
            with mock.patch.object(runner, 'N', n), mock.patch.dict('sys.modules', {'torch': torch}), \
                 mock.patch.object(runner, 'verify_baseline', return_value={}), \
                 mock.patch.object(runner, 'bind', return_value=(source, rooms, meta, {}, {})), \
                 mock.patch.object(runner, 'control_predictions', return_value=np.zeros((2, n, 57))), \
                 mock.patch.object(runner, 'runtime_scope', return_value=nullcontext()), \
                 mock.patch.object(runner, 'module', side_effect=[op, evaluator]), \
                 mock.patch.object(runner, 'run_folds', side_effect=fake_folds), \
                 mock.patch.object(runner, 'labels_at', side_effect=evaluate_labels) as label_access, \
                 mock.patch.object(runner, 'parser') as cli:
                cli.return_value.parse_args.return_value = args
                self.assertEqual(runner.main([]), 0)
            label_access.assert_called_once()
            evaluator.evaluate.assert_called_once()
            summary = runner.read(Path(args.out_dir) / 'summary.json')
            self.assertTrue(summary['completed'])
            self.assertTrue(summary['engineering_passed'])
            self.assertEqual(summary['decision'], 'stop')
            self.assertFalse(summary['formal_eligible'])
            self.assertFalse(summary['method_success'])
            runner.check_seal(Path(args.out_dir), 'evaluation_seal.json')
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
                interrupt.assert_called_once_with()
                with self.assertRaises(TimeoutError):
                    terminal.check()


if __name__ == '__main__':
    unittest.main(verbosity=2)
