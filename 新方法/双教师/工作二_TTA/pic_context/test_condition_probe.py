"""Six CPU-only synthetic/mock tests; no torch, checkpoint, GPU, or query GT."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

spec = importlib.util.spec_from_file_location('condition_probe_tested', Path(__file__).with_name('condition_probe.py'))
probe = importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)
helper = probe.load_helper(Path(__file__).with_name('smoke.py'), probe.HELPER_SHA)


class ConditionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.root = Path(self.tmp.name)
        rng = np.random.default_rng(23); palette = rng.normal(size=(6, 3)).astype(np.float32)
        self.data = dict(support=rng.normal(size=(379, 3)).astype(np.float32),
            query=rng.normal(size=(1024, 3)).astype(np.float32), palette=palette,
            target=palette[np.arange(379) % 6], ids=np.arange(1024, dtype=np.int64), raw=np.zeros((1024, 3)))
        asset = self.root / 'immutable.input'; asset.write_bytes(b'fixture input, not checkpoint')
        self.data.update(paths={'fixture': str(asset)}, identity={'fixture': helper.sha(asset)})
        self.baseline = self.root / 'baseline'; self.baseline.mkdir()
        helper.atomic(self.baseline / 'inputs.npz', dict(support_xyz=self.data['support'], query_xyz=self.data['query'],
            support_target=self.data['target'], palette=self.data['palette']), True)
        seal = dict(status='sealed', query_labels_read=False, worker_sha256=probe.HELPER_SHA,
            inputs=self.data['identity'], support_label_rows=379, full57=False,
            files={'inputs.npz': helper.sha(self.baseline / 'inputs.npz')})
        helper.atomic(self.baseline / 'smoke_seal.json', seal)
        seal_sha = helper.sha(self.baseline / 'smoke_seal.json')
        helper.atomic(self.baseline / 'summary.json', dict(status='completed', completed=True, engineering_passed=True,
            query_labels_read=False, isolation={'passed': True}, smoke_seal_sha256=seal_sha))
        summary_sha = helper.sha(self.baseline / 'summary.json')
        patch = mock.patch.multiple(probe, BASELINE_SEAL_SHA=seal_sha, BASELINE_SUMMARY_SHA=summary_sha)
        patch.start(); self.addCleanup(patch.stop)
        self.args = SimpleNamespace(baseline_dir=str(self.baseline), baseline_summary_sha256=summary_sha,
            baseline_seal_sha256=seal_sha, map_full_raw=False, smoke_helper=str(Path(__file__).with_name('smoke.py')))

    def terminal(self):
        out = self.root / 'out'; out.mkdir(); return helper.Terminal(out)

    def prediction(self):
        center = np.repeat((np.arange(64) % 6)[None], 5, axis=0); center[1] = (center[0] + 1) % 6
        distance = np.ones((5, 64, 6), np.float32)
        for i in range(5): distance[i, np.arange(64), center[i]] = 0
        colors = np.zeros((5, 1, 2048, 3), np.float32); colors[2] = .01; colors[3] = .02
        return dict(branch=np.asarray(probe.BRANCHES), center=center, distance=distance, rebuild=colors,
            loss=np.arange(5, dtype=np.float64), sample=center[:, np.arange(1024) % 64])

    def reencode_distance(self, pred):
        pred['distance'].fill(1)
        for i in range(5): pred['distance'][i, np.arange(64), pred['center'][i]] = 0

    def test_01_pinned_helper_and_baseline_identity_and_tamper(self):
        self.assertEqual(helper.sha(self.args.smoke_helper), probe.HELPER_SHA)
        with self.assertRaisesRegex(ValueError, 'helper SHA'):
            probe.load_helper(self.args.smoke_helper, '0' * 64)
        receipt = probe.bind_baseline(self.args, helper, self.data)
        self.assertFalse(receipt['initial_process_rng_compared'])
        changed = dict(self.data, identity={'fixture': '0' * 64})
        with self.assertRaisesRegex(ValueError, 'identity mismatch'): probe.bind_baseline(self.args, helper, changed)
        with (self.baseline / 'inputs.npz').open('ab') as stream: stream.write(b'tampered')
        with self.assertRaisesRegex(ValueError, 'evidence changed'): probe.bind_baseline(self.args, helper)

    def test_02_exact_five_interventions_sattolo_hist_and_bindings(self):
        original = {k: v.copy() for k, v in self.data.items() if isinstance(v, np.ndarray)}
        arms = probe.interventions(self.data); order = arms['sattolo_permutation']; codes = arms['support_palette_index']
        np.testing.assert_array_equal(np.sort(order), np.arange(379)); self.assertTrue(np.all(order != np.arange(379)))
        np.testing.assert_array_equal(order, probe.sattolo()); self.assertEqual(tuple(arms['branch']), probe.BRANCHES)
        np.testing.assert_array_equal(codes[1], (codes[0] + 1) % 6)
        np.testing.assert_array_equal(codes[2], codes[0][order]); np.testing.assert_array_equal(codes[3], codes[0])
        np.testing.assert_array_equal(np.bincount(codes[2], minlength=6), np.bincount(codes[0], minlength=6))
        np.testing.assert_array_equal(arms['support_xyz'][3], self.data['support'][order])
        np.testing.assert_array_equal(arms['support_target'][3], self.data['target'])
        for i in (0, 1, 2, 4): np.testing.assert_array_equal(arms['support_xyz'][i], self.data['support'])
        np.testing.assert_array_equal(arms['support_target'][4], np.repeat(self.data['palette'][0][None], 379, axis=0))
        for key, value in original.items(): np.testing.assert_array_equal(self.data[key], value)

    def test_03_phase_gate_unique_correct_and_nonuniform_and_ties(self):
        pred = self.prediction(); result = probe.evaluate_arrays(pred)
        self.assertTrue(result['conditions_passed']); self.assertEqual(result['phase_A'], [0., 1., 0., 0., 0., 0.])
        self.assertEqual(result['phase_sum'], 1.)
        pred['center'][0].fill(4); pred['center'][1].fill(5); self.reencode_distance(pred)
        self.assertTrue(probe.evaluate_arrays(pred)['code_equivariance_passed'])  # Nonuniform is allowed.
        pred['center'][1, 32:] = 0; self.reencode_distance(pred)
        tied = probe.evaluate_arrays(pred); self.assertFalse(tied['code_equivariance_passed'])
        self.assertEqual(tied['phase_A'][1], tied['phase_A'][2])
        pred['center'][1].fill(4); self.reencode_distance(pred)
        wrong = probe.evaluate_arrays(pred); self.assertFalse(wrong['conditions_passed']); self.assertEqual(wrong['phase_A'][0], 1.)

    def test_04_both_controls_allclose_finite_shape_and_descriptive_only(self):
        pred = self.prediction(); pred['rebuild'][2:4] = 1e-7
        result = probe.evaluate_arrays(pred)
        self.assertTrue(result['both_correspondence_controls_allclose']); self.assertFalse(result['conditions_passed'])
        pred['rebuild'][3] = 1e-4
        result = probe.evaluate_arrays(pred); self.assertTrue(result['input_effect_passed'])
        self.assertTrue(result['slot_color_distance_descriptive_only']); self.assertTrue(result['input_sensitivity_is_not_semantic_accuracy'])
        pred['loss'][2] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'): probe.evaluate_arrays(pred)
        pred = self.prediction(); pred['rebuild'] = pred['rebuild'][:, :, :64]
        with self.assertRaisesRegex(ValueError, 'schema'): probe.evaluate_arrays(pred)

    def test_05_evaluation_requires_all_predictions_sealed_and_rejects_tamper(self):
        term = self.terminal(); helper.atomic(term.out / 'predictions.npz', self.prediction(), True)
        with self.assertRaises(FileNotFoundError): probe.evaluate_conditions(helper, term.out)
        seal = dict(status='sealed', query_labels_read=False, all_five_predictions_saved=True,
            files={'predictions.npz': helper.sha(term.out / 'predictions.npz')})
        helper.atomic(term.out / 'prediction_seal.json', seal)
        self.assertTrue(probe.evaluate_conditions(helper, term.out)['conditions_passed'])
        with (term.out / 'predictions.npz').open('ab') as stream: stream.write(b'tamper')
        with self.assertRaisesRegex(ValueError, 'evidence changed'): probe.evaluate_conditions(helper, term.out)

    def test_06_mock_execute_seal_before_gates_immutable_terminal_and_failure(self):
        term = self.terminal(); original = probe.evaluate_conditions
        def mock_run(a, data, terminal, helpers):
            self.assertIs(helpers, helper); self.assertIs(data, self.data)
            terminal.put('predictions.npz', self.prediction(), True)
            terminal.put('state_check.json', dict(byte_identical=True))
            return dict(all_five_predictions_saved=True, forward_count=5, strict_load_count=1)
        def evaluate_after_seal(helpers, out):
            self.assertTrue((out / 'prediction_seal.json').exists()); self.assertFalse((out / 'condition_metrics.json').exists())
            return original(helpers, out)
        with mock.patch.object(helper, 'prepare', return_value=self.data), mock.patch.object(probe, 'run_conditions', side_effect=mock_run), \
             mock.patch.object(probe, 'evaluate_conditions', side_effect=evaluate_after_seal):
            result = probe.execute(self.args, term, helper)
        self.assertEqual(result['decision'], 'conditions_pass'); self.assertTrue(result['engineering_passed'])
        self.assertFalse(result['method_success']); self.assertFalse(result['full57']); term.finish(result)
        for name in ('prediction_seal.json', 'condition_seal.json'):
            seal = json.loads((term.out / name).read_text()); probe.sealed_files(helper, term.out, seal)
            self.assertFalse({'summary.json', 'run.json', 'progress.json'} & set(seal['files']))
        failing = self.root / 'failed'; failing.mkdir(); other = helper.Terminal(failing)
        try:
            with mock.patch.object(helper, 'prepare', return_value=self.data), \
                 mock.patch.object(probe, 'run_conditions', side_effect=RuntimeError('primary condition failure')):
                probe.execute(self.args, other, helper)
        except RuntimeError as error: other.finish({}, error)
        record = json.loads((failing / 'summary.json').read_text())
        self.assertEqual(record['primary_error']['message'], 'primary condition failure')
        self.assertIn('run_conditions', record['primary_error']['traceback'])
        self.assertFalse((failing / 'prediction_seal.json').exists()); self.assertTrue((failing / 'failure_cost.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
