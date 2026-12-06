"""Small CPU-only tests of registered selection integration."""
import copy
import hashlib
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('registered_select', str(ROOT/'select.py'))
selection = importlib.util.module_from_spec(spec); spec.loader.exec_module(selection)
core_path = ROOT.parent/'feature_preprocess'/'operators.py'
if not core_path.is_file():
    core_path = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_20261108/code_v1/operators.py')
spec = importlib.util.spec_from_file_location('feature_core', str(core_path))
core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
# NumPy versions can produce different random normal bytes; never weaken the production hash.
selection.W_SHA = hashlib.sha256(core.calibration.make_projection().tobytes()).hexdigest()


class Terminal:
    def __init__(self):
        self.fit_count = self.oof_fit_count = self.final_fit_count = self.temperature_fit_count = 0
        self.cost = {}
    def progress(self, phase): pass
    def check(self): pass


class FakeCore:
    calibration = core.calibration
    select_global = staticmethod(core.select_global)
    def __init__(self, kind='source'):
        self.kind = kind
    def fit_oof(self, features, labels, rooms, variant, device, on_solve, check):
        folds = np.unique(rooms); n = len(labels)
        for room in folds:
            for ridge in selection.RIDGES:
                check(); on_solve(dict(room=str(room), lambda_rel=ridge))
        scores = {}
        for ridge in selection.RIDGES:
            s = np.zeros((n, 57), np.float64)
            if self.kind == variant:
                s[np.arange(n), labels] = 4.
            scores[ridge] = s
        return dict(scores_by_lambda=scores, fold_rooms=folds.copy(),
                    fold_mean=np.zeros((len(folds), 256 if variant == 'cl2' else 0), np.float64),
                    fold_train_count=np.asarray([n-(rooms == r).sum() for r in folds], np.int64),
                    fold_actual_lambda=np.ones((len(folds), 3), np.float64),
                    fold_residual=np.zeros((len(folds), 3), np.float64), fit_count=3*len(folds))
    def fit_final(self, features, labels, rooms, variant, lambda_rel, device):
        return dict(B=np.zeros((256, 57), np.float64),
                    mean=np.zeros(256 if variant == 'cl2' else 0, np.float64),
                    actual_lambda=1., relative_residual=0.)


def fixture(raw_good=False, rooms_count=3):
    labels = np.tile(np.arange(57, dtype=np.int64), rooms_count)
    rooms = np.repeat(np.asarray(['scene%04d' % i for i in range(rooms_count)]), 57)
    scenes = np.asarray([r+'_00' for r in rooms])
    n = len(labels)
    source = dict(row_index=np.arange(n, dtype=np.int64), scene=scenes,
                  point_id=np.tile(np.arange(57, dtype=np.int64), rooms_count),
                  feat=np.ones((n, 256), np.float32), prob=np.full((n, 57), 1/57, np.float32))
    scores = {}
    for ridge in selection.RIDGES:
        value = np.zeros((n, 57), np.float64)
        if raw_good:
            value[np.arange(n), labels] = 4.
        scores[ridge] = value
    row = core.calibration.calibrate_select(source['prob'], scores, labels, rooms)
    row.pop('oof_prob')
    old_oof = dict(row_index=source['row_index'].copy(), point_id=source['point_id'].copy(),
                   scene=scenes.copy(), room=rooms.copy(), label=labels.copy(),
                   source_prob=source['prob'].copy(), weight=core.calibration.training_weights(labels, rooms))
    for ridge, suffix in selection.RIDGES.items(): old_oof['linear_score_'+suffix] = scores[ridge]
    fitted = row['alpha'] != 0
    models = dict(W=core.calibration.make_projection(), linear_B=np.zeros((256 if fitted else 0, 57), np.float64),
                  linear_fitted=np.asarray(fitted), linear_lambda_abs=np.asarray(1. if fitted else 0., np.float64),
                  linear_residual=np.asarray(0., np.float64))
    old = dict(variants={'linear': row}, projection_sha256=selection.W_SHA, query_labels_read=False,
               source_model_saw_support=True, selection_is_unbiased_evaluation=False)
    files = {'models.npz': '1'*64}
    ctx = dict(regis=2, entry=dict(rooms=rooms_count, rows=n, old_selection_files=files,
               old_selection_seal_sha256='2'*64,
               raw_selection={k: row[k] for k in ('lambda_rel', 'temperature', 'alpha')}))
    return source, labels, rooms, old, models, old_oof, {'files': files}, ctx


def run(data, kind='source'):
    source, labels, rooms, old, models, oof, seal, ctx = data
    terminal = Terminal()
    return selection.run_selection(source, labels, rooms, old, models, oof, seal, FakeCore(kind), terminal, ctx), terminal


class SelectionTests(unittest.TestCase):
    def test_source_raw_zero_is_exact_and_empty(self):
        data = fixture(); (chosen, oof, models), terminal = run(data)
        self.assertEqual(chosen['winner']['alpha'], 0)
        self.assertEqual(oof['raw_prob'].dtype, np.float32)
        self.assertEqual(oof['raw_prob'].tobytes(), data[0]['prob'].tobytes())
        self.assertEqual(models['raw_lambda_abs'].shape, (0,))
        self.assertEqual(models['raw_residual'].shape, (0,))
        self.assertEqual((terminal.oof_fit_count, terminal.final_fit_count, terminal.temperature_fit_count), (18, 0, 6))

    def test_dynamic_rooms_and_selected_cl2(self):
        data = fixture(rooms_count=2); (chosen, _, models), terminal = run(data, 'cl2')
        self.assertEqual(chosen['winner']['variant'], 'cl2')
        self.assertEqual(chosen['physical_room_count'], 2)
        self.assertEqual((terminal.oof_fit_count, terminal.final_fit_count, terminal.temperature_fit_count), (12, 1, 6))
        self.assertTrue(models['cl2_fitted']); self.assertEqual(models['cl2_mean'].shape, (256,))

    def test_raw_winner_reused_without_refit(self):
        data = fixture(raw_good=True); (chosen, _, models), terminal = run(data)
        self.assertEqual(chosen['winner']['variant'], 'raw')
        self.assertEqual(models['raw_B'].tobytes(), data[4]['linear_B'].tobytes())
        self.assertEqual(terminal.final_fit_count, 0)

    def test_reject_old_row_identity_change(self):
        data = fixture(); data[5]['point_id'][0] += 1
        with self.assertRaisesRegex(ValueError, 'old OOF identity'): run(data)

    def test_reject_old_raw_nll_change(self):
        data = fixture(); data[3]['variants']['linear']['grid'][1]['nll'] += .01
        with self.assertRaisesRegex(ValueError, 'raw grid NLL'): run(data)

    def test_reject_global_grid_and_room_count_change(self):
        data = fixture(); (chosen, _, models), _ = run(data)
        bad = copy.deepcopy(chosen); bad['grid'][1]['nll'] += .1
        with self.assertRaises(ValueError): selection.validate_new_selection(bad, models, data[7])
        bad = copy.deepcopy(chosen); bad['physical_room_count'] += 1
        with self.assertRaisesRegex(ValueError, 'fit counts'): selection.validate_new_selection(bad, models, data[7])


if __name__ == '__main__': unittest.main()
