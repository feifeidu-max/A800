"""Four NumPy/mock N21 runner tests; no real bank, GT, torch training, or GPU."""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

spec = importlib.util.spec_from_file_location('_n21_runner_tests', Path(__file__).with_name('run_support.py'))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def prepared(features, labels, rooms, rows):
    """Synthetic relationships only: nearest-neighbour semantics belong to core tests."""
    anchors = np.arange(len(rows))
    shuffled = np.random.Generator(np.random.PCG64(20261107)).permutation(labels)
    counts = np.asarray([len(np.unique(rooms[labels == c])) for c in range(runner.C)])
    data = dict(label=labels.copy(), room=rooms.copy(), row=rows.copy(), shuffled_label=shuffled,
                anchor_index=anchors, anchor_row=rows.copy(), eligible_classes=np.arange(runner.C),
                excluded_classes=np.asarray([], np.int64), class_room_count=counts,
                anchor_count_by_class=np.bincount(labels, minlength=runner.C),
                metric_weight=np.full(len(rows), 1 / len(rows), np.float64))
    for branch in runner.ARMS[1:]:
        y = shuffled if branch == 'triplet_rowshuffle' else labels
        positive, negative = [], []
        for i in anchors:
            allowed = anchors != i
            if branch != 'triplet_allroom':
                allowed &= rooms != rooms[i]
            positive.append(np.flatnonzero(allowed & (y == y[i]))[0])
            negative.append(np.flatnonzero(allowed & (y != y[i]))[0])
        for kind, index in (('anchor', anchors), ('positive', np.asarray(positive)), ('negative', np.asarray(negative))):
            data[branch + '_' + kind + '_index'] = index
            data[branch + '_' + kind + '_row'] = rows[index]
    return data


class RunnerTests(unittest.TestCase):
    def test_split_is_sealed_before_selected_labels_and_authorization(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(runner, 'N', 120):
            root = Path(folder)
            labels = (np.arange(runner.N) % 57).astype(np.int64)
            rooms = np.full(runner.N, 'train_room')
            rooms[[0, 2, 119]] = 'held_room'; labels[rooms == 'held_room'] = -999999
            bank = root / 'bank.npz'; np.savez_compressed(bank, label=labels)
            source = dict(scene=rooms.copy(), point_id=np.arange(runner.N))
            meta = dict(allowed_labels_by_scene={'train_room': list(range(57)), 'held_room': []})
            original = runner.labels_at
            def guarded(path, mask):
                runner.check_seal(root / 'folds/fold000', 'split_seal.json')
                np.testing.assert_array_equal(mask, rooms != 'held_room')
                return original(path, mask)
            with mock.patch.object(runner, 'labels_at', side_effect=guarded) as access:
                _, train, held, actual = runner.prepare_outer(bank, root, source, rooms, 'held_room', 0, meta)
            access.assert_called_once()
            np.testing.assert_array_equal(actual, labels[train])
            self.assertTrue(np.all(labels[held] == -999999))
            with self.assertRaisesRegex(ValueError, 'invalid authorized'):
                original(bank, np.ones(runner.N, bool))
            with self.assertRaisesRegex(ValueError, 'unauthorized'):
                runner.authorize(actual, rooms[train], dict(allowed_labels_by_scene={'train_room': [0]}))

    def test_mock_folds_prepare_once_for_eight_fits_save_all_and_preserve_controls(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.multiple(runner, N=90, C=3, FOLDS=3):
            root = Path(folder)
            labels = np.tile(np.repeat(np.arange(3), 10), 3)
            rooms = np.repeat(np.asarray(['a', 'b', 'c']), 30)
            source = dict(row_index=np.arange(90), scene=rooms.copy(), point_id=np.arange(90),
                          coord=np.zeros((90, 3), np.float32), feat=np.random.default_rng(11).normal(size=(90, 256)).astype(np.float32),
                          prob=np.full((90, 3), 1 / 3, np.float32))
            bank = root / 'bank.npz'; np.savez(bank, label=labels)
            out = root / 'run'; out.mkdir()
            controls = np.broadcast_to(source['prob'].astype(np.float64), (2, 90, 3)).copy()
            calls, ids = [], {}
            def fake_fit(feat, p0, y, r, row, head, branch, seed, base_ops, triplets, device):
                self.assertEqual(device, 'cuda:0')
                key = tuple(row)
                self.assertEqual(ids.setdefault(key, id(triplets)), id(triplets))
                calls.append((key, seed, branch))
                state = dict(A=np.zeros((16, 256)), mu=feat.astype(np.float64).mean(0), s=np.asarray(1.),
                             U=np.eye(256, 16), P=np.eye(256), head_order=np.arange(3), branch=branch, seed=seed)
                return dict(state=state, scaler=dict(mu=state['mu'], s=state['s']), featuremap=dict(U=state['U'], seed=seed),
                            trace=[dict(step=i, loss=1., ce=1., reg=0., a_norm=0.) for i in range(201)],
                            diagnostics=dict(updates=200, nested=dict(mass=np.asarray([1 / 3] * 3))))
            def fake_predict(feat, p0, state, head, base_ops):
                return dict(prob=p0.copy(), logit_difference=np.zeros((len(p0), 3)), delta=np.zeros((len(p0), 256)), zero_anchor_exact=True)
            op = SimpleNamespace(prepare_triplets=mock.Mock(side_effect=prepared), fit_one=mock.Mock(side_effect=fake_fit),
                                 predict=mock.Mock(side_effect=fake_predict))
            torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda _: None))
            meta = dict(allowed_labels_by_scene={r: list(range(3)) for r in ('a', 'b', 'c')})
            costs = runner.run_folds(SimpleNamespace(bank=bank), out, runner.Terminal(out), source, rooms, meta, op, None, {}, controls, torch)
            self.assertEqual(op.prepare_triplets.call_count, 3)
            self.assertEqual(op.fit_one.call_count, 24)
            self.assertEqual(costs['updates_per_fit'], 200)
            self.assertEqual(costs['triplet_prepare_calls'], 3)
            for key in ids:
                self.assertEqual({(seed, branch) for rows, seed, branch in calls if rows == key},
                                 {(seed, branch) for seed in runner.SEEDS for branch in runner.ARMS})
            with np.load(out / 'predictions.npz', allow_pickle=False) as pack:
                self.assertEqual(pack['prob'].shape, (2, 7, 90, 3))
                np.testing.assert_array_equal(pack['coverage'], 1)
                np.testing.assert_array_equal(pack['prob'][0, 5:], controls)
                np.testing.assert_array_equal(pack['branches'], runner.BRANCHES)
            diagnostics = out / 'folds/fold000/seed42_ce_only_diagnostics.npz'
            with np.load(diagnostics, allow_pickle=False) as data:
                self.assertIn('_structure_json', data.files)
                self.assertTrue(all(data[k].dtype.kind != 'O' for k in data.files))
            self.assertEqual(len(runner.read(out / 'folds/fold000/seed42_ce_only_trace.json')), 201)
            self.assertEqual(len(list(out.glob('folds/*/*_state.npz'))), 24)

    def test_frozen_control_whitelist_zero_anchor_and_no_pickle(self):
        with tempfile.TemporaryDirectory() as folder:
            root, n = Path(folder), 6
            p0 = np.zeros((n, 57), np.float32); p0[:, 0], p0[:, 1] = .2, .8
            rooms = np.asarray(['a'] * 3 + ['b'] * 3)
            source = dict(prob=p0, row_index=np.arange(n), scene=rooms.copy(), point_id=np.arange(n), coord=np.zeros((n, 3), np.float32))
            prob = np.broadcast_to(p0.astype(np.float64), (2, 5, n, 57)).copy()
            values = {k: v for k, v in source.items() if k != 'prob'}
            values.update(prob=prob, pred=prob.argmax(3), branches=np.asarray(['source', 'unconstrained', 'random_null', 'base_KL', 'base_null']),
                          residual_feature_seed=np.asarray([42, 43]), room=rooms, fold_room=np.asarray(['a', 'b']),
                          fold_id=np.asarray([0] * 3 + [1] * 3), coverage=np.ones(n), label=np.full(n, -999999))
            path = root / 'controls.npz'; np.savez(path, **values)
            original = np.load
            class Guard:
                def __init__(self, *a, **kw):
                    self.archive = original(*a, **kw); self.files = self.archive.files
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    self.archive.close()
                def __getitem__(self, key):
                    if 'label' in key:
                        raise AssertionError('forbidden control label access')
                    return self.archive[key]
            with mock.patch.object(runner.np, 'load', side_effect=Guard):
                np.testing.assert_array_equal(runner.control_predictions(path, source, rooms), prob[:, 1])
            prediction = dict(prob=p0.copy(), logit_difference=np.zeros((n, 57)), delta=np.zeros((n, 256)), zero_anchor_exact=True)
            runner.check_prediction(prediction, p0, dict(A=np.zeros((16, 256))))
            prediction['prob'][0, 0] = np.nextafter(p0[0, 0], np.float32(1.))
            with self.assertRaisesRegex(ValueError, 'byte copy'):
                runner.check_prediction(prediction, p0, dict(A=np.zeros((16, 256))))
            values['branches'][1] = 'base_null'; np.savez(path, **values)
            with self.assertRaisesRegex(ValueError, 'branches/seeds'):
                runner.control_predictions(path, source, rooms)
            with self.assertRaisesRegex(ValueError, 'no-pickle'):
                runner.save(root / 'object.npz', dict(bad=np.asarray([{}], object)))

    def test_A_cost_gate_full_prediction_seal_before_labels_and_scientific_stop_rc0(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); base = root / 'baseline'; base.mkdir()
            args = SimpleNamespace(**{a.dest: 'unused' for a in runner.parser()._actions if a.required})
            args.baseline_dir, args.out_dir = str(base), str(root / 'run')
            runner.write(base / 'cost.json', dict(fit_total_seconds=20.))
            seal = dict(status='sealed', fit_count=8, held_labels_interpreted=False, held_evaluation=False,
                        inputs=runner.expected_identity(args), files={'cost.json': runner.sha(base / 'cost.json')})
            runner.write(base / 'snapshot_seal.json', seal)
            args.baseline_seal_sha256 = runner.sha(base / 'snapshot_seal.json')
            summary = dict(completed=True, engineering_passed=True, method_success=False, decision='engineering_only',
                           fit_count=8, held_labels_interpreted=False, held_evaluation=False, snapshot_seal_sha256=args.baseline_seal_sha256)
            runner.write(base / 'summary.json', summary); args.baseline_summary_sha256 = runner.sha(base / 'summary.json')
            self.assertEqual(runner.verify_baseline(args)['projected_fit_seconds'], 3820.)
            runner.write(base / 'cost.json', dict(fit_total_seconds=40.))
            with self.assertRaisesRegex(ValueError, 'sealed file changed'):
                runner.verify_baseline(args)
            seal['files']['cost.json'] = runner.sha(base / 'cost.json'); runner.write(base / 'snapshot_seal.json', seal)
            args.baseline_seal_sha256 = runner.sha(base / 'snapshot_seal.json')
            summary['snapshot_seal_sha256'] = args.baseline_seal_sha256; runner.write(base / 'summary.json', summary)
            args.baseline_summary_sha256 = runner.sha(base / 'summary.json')
            with self.assertRaisesRegex(ValueError, 'exceeds fixed7200'):
                runner.verify_baseline(args)
            labels = np.repeat(np.arange(57), 2); n = len(labels); rooms = np.tile(np.asarray(['a', 'b']), 57)
            source = dict(row_index=np.arange(n), scene=rooms, point_id=np.arange(n), coord=np.zeros((n, 3), np.float32),
                          feat=np.zeros((n, 256), np.float32), prob=np.full((n, 57), 1 / 57, np.float32))
            head = root / 'head.npz'; np.savez(head, dummy=np.asarray(1.)); args.head_state = str(head)
            evaluator = SimpleNamespace(BRANCHES=runner.BRANCHES, evaluate=mock.Mock(return_value=dict(decision='stop')))
            base_ops = SimpleNamespace(prepare_head=lambda *a, **kw: {})
            torch = SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda _: 0, max_memory_reserved=lambda _: 0))
            def fake_folds(args, out, terminal, source, room, meta, op, base_ops, head, controls, torch):
                self.assertFalse((out / 'prediction_seal.json').exists())
                prob = np.broadcast_to(source['prob'].astype(np.float64), (2, 7, n, 57)).copy()
                runner.save(out / 'predictions.npz', dict(prob=prob, pred=prob.argmax(3), branches=np.asarray(runner.BRANCHES), room=room))
                return dict(fit_count=1528)
            def labels_after_seal(path, mask):
                runner.check_seal(args.out_dir, 'prediction_seal.json')
                self.assertEqual(mask.shape, (n,)); self.assertTrue(mask.all())
                return labels
            meta = dict(allowed_labels_by_scene={r: list(range(57)) for r in ('a', 'b')})
            baseline = dict(seal_name='snapshot_seal.json')
            with mock.patch.object(runner, 'N', n), mock.patch.dict('sys.modules', {'torch': torch}), \
                 mock.patch.object(runner, 'verify_baseline', return_value=baseline), \
                 mock.patch.object(runner, 'bind', return_value=(source, rooms, meta, {}, {})), \
                 mock.patch.object(runner, 'control_predictions', return_value=np.zeros((2, n, 57))), \
                 mock.patch.object(runner, 'runtime_scope', return_value=nullcontext()), \
                 mock.patch.object(runner, 'module', side_effect=[SimpleNamespace(BRANCHES=runner.ARMS), base_ops, evaluator]), \
                 mock.patch.object(runner, 'run_folds', side_effect=fake_folds), \
                 mock.patch.object(runner, 'labels_at', side_effect=labels_after_seal) as access, mock.patch.object(runner, 'parser') as cli:
                cli.return_value.parse_args.return_value = args
                self.assertEqual(runner.main([]), 0)
                with self.assertRaisesRegex(ValueError, 'fresh B'):
                    runner.main([])
            access.assert_called_once(); evaluator.evaluate.assert_called_once()
            actual = runner.read(Path(args.out_dir) / 'summary.json')
            self.assertTrue(actual['completed']); self.assertTrue(actual['engineering_passed'])
            self.assertEqual(actual['decision'], 'stop'); self.assertFalse(actual['method_success'])
            runner.check_seal(args.out_dir, 'evaluation_seal.json')
            runner.write(root / 'bad_seal.json', dict(status='sealed', files={'../escape': 'bad'}))
            with self.assertRaisesRegex(ValueError, 'unsafe seal'):
                runner.check_seal(root, 'bad_seal.json')


if __name__ == '__main__':
    unittest.main(verbosity=2)
