"""Synthetic label-isolation and seal checks; never reads experiment data."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np

spec = importlib.util.spec_from_file_location('_n16_support_runner_test', Path(__file__).with_name('run_support.py'))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def test_label_reader_interprets_train_rows_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'synthetic_bank.npz'
            labels = (np.arange(7135) % 57).astype(np.int64)
            mask = np.ones(7135, bool)
            mask[[0, 1, 300, 5000, 7134]] = False
            labels[~mask] = -999
            np.savez_compressed(path, label=labels)
            np.testing.assert_array_equal(runner.labels_at(path, mask), labels[mask])
            with self.assertRaisesRegex(ValueError, 'invalid authorized'):
                runner.labels_at(path, np.ones(7135, bool))

    def test_prediction_seal_detects_mutation_and_path_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'folds' / 'fold000'
            data.mkdir(parents=True)
            runner.save(data / 'state.npz', dict(A=np.zeros((16, 256))))
            key = 'folds/fold000/state.npz'
            runner.write(root / 'prediction_seal.json', dict(status='sealed', files={key: runner.sha(root / key)}))
            runner.check_seal(root, 'prediction_seal.json')
            with (root / key).open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'sealed file changed'):
                runner.check_seal(root, 'prediction_seal.json')
            runner.write(root / 'prediction_seal.json', dict(status='sealed', files={'../escape.npz': 'bad'}))
            with self.assertRaisesRegex(ValueError, 'unsafe seal'):
                runner.check_seal(root, 'prediction_seal.json')

    def test_terminal_keeps_effect_stop_as_completed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            terminal = runner.Terminal(root)
            terminal.finish(dict(decision='stop', engineering_passed=True))
            summary = json.loads((root / 'summary.json').read_text())
            self.assertTrue(summary['completed'])
            self.assertEqual(summary['status'], 'completed')
            self.assertEqual(summary['decision'], 'stop')
            self.assertFalse(summary['method_success'])
            self.assertFalse(summary['automatic_next_stage'])

    def test_primary_exception_survives_secondary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            terminal = runner.Terminal(root)
            terminal.finish({}, ValueError('primary'), ['cleanup issue'])
            summary = json.loads((root / 'summary.json').read_text())
            self.assertFalse(summary['completed'])
            self.assertEqual(summary['primary_error']['message'], 'primary')
            self.assertEqual(summary['secondary_errors'], ['cleanup issue'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
