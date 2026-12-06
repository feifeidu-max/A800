"""Five CPU-only synthetic tests for the registration 3/4/5 worker."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REMOTE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
LOCAL = (ROOT/'random_discriminant'/'operators.py').is_file()
RANDOM = ROOT/'random_discriminant'/'operators.py' if LOCAL else REMOTE/'work2_random_discriminant_20261108'/'code_v1'/'operators.py'
CALIBRATION = ROOT/'score_calibration'/'operators.py' if LOCAL else REMOTE/'work2_score_calibration_20261108'/'code_v1'/'operators.py'
WORKER = ROOT/'score_calibration'/'run.py' if LOCAL else REMOTE/'work2_score_calibration_20261108'/'code_v1'/'run.py'
CACHE = ROOT/'frozen_cache'/'run.py' if LOCAL else REMOTE/'work2_frozen_cache_20261108'/'code_v1'/'run.py'
os.environ['RANDOM_DISCRIMINANT_CORE_PATH'] = str(RANDOM)
M = module(HERE/'run.py', '_regis345_test_worker')
OP = module(RANDOM, '_regis345_test_random')
CAL = module(CALIBRATION, '_regis345_test_calibration')
CAL_WORKER = module(WORKER, '_regis345_test_calibration_worker')
REF = module(CACHE, '_regis345_test_cache')
torch.set_num_threads(4)


def ledger():
    entries = {}
    for regis in (3, 4, 5):
        prefix = str(regis)
        entries[prefix] = dict(regis=regis, shot=5, registration_seed=regis*10,
            config_path='/tmp/cfg_regis%s.py' % regis, original_config_path='/tmp/original%s.py' % regis,
            checkpoint_path='/tmp/regis%s.pth' % regis, registration_path='/tmp/sc200_%s.txt' % regis,
            config_sha256=prefix*64, checkpoint_sha256=str(regis+1)*64,
            registration_sha256=str(regis+2)*64, model_state_sha256=str(regis+3)*64,
            model_state_tensor_count=494)
    return dict(schema_version=1, dataset='ScanNet200', data_root='/datasets/public/ScanNet200',
                source_root='/duqifei/duqifei/fewshot/HOP3D', protocol_sha256='a'*64, registrations=entries)


def support():
    labels = np.tile(np.arange(57, dtype=np.int32), 2)
    scenes = np.repeat(np.asarray(['scene9000_00', 'scene9001_00']), 57)
    n = len(labels); rng = np.random.default_rng(41)
    features = rng.normal(size=(n, 256)).astype(np.float32)
    points = np.tile(np.arange(57, dtype=np.int64), 2)
    coords = rng.normal(size=(n, 3)).astype(np.float32)
    prob = np.full((n, 57), 1./57, dtype=np.float32)
    source = dict(row_index=np.arange(n, dtype=np.int64), scene=scenes, point_id=points, coord=coords,
                  feat=features, prob=prob)
    bank = dict(scene=scenes.copy(), point_id=points.copy(), coord=coords.copy(), feat=features.copy(),
                label=labels, patch=np.zeros(n, dtype=np.int32))
    manifest = dict(allowed_labels_by_scene={scene: list(range(57)) for scene in scenes})
    return source, bank, manifest


def geometry(root, scene, n):
    directory = root/'val'/scene; directory.mkdir(parents=True)
    entries = {}
    for kind in ('coord', 'color', 'normal'):
        path = directory/(kind+'.npy'); np.save(path, np.zeros((n, 3), dtype=np.float32))
        entries[kind] = dict(path=str(path), sha256=M.sha(path), shape=[n, 3], dtype='float32', bytes=path.stat().st_size)
    return dict(scene=scene, physical_room=scene[:9], points=n, geometry=entries)


class HookHandle:
    def __init__(self, hooks, callback): self.hooks, self.callback = hooks, callback
    def remove(self): self.hooks.remove(self.callback)


class DummyModel:
    training = False
    def __init__(self): self.pre, self.post = [], []
    def parameters(self): return []
    def register_forward_pre_hook(self, callback):
        self.pre.append(callback); return HookHandle(self.pre, callback)
    def register_forward_hook(self, callback):
        self.post.append(callback); return HookHandle(self.post, callback)
    def __call__(self):
        for cb in self.pre: cb(self, ())
        for cb in self.post: cb(self, (), None)


class FakeExtractor:
    def __init__(self, seed, model_sha): self.seed = seed; self.model_sha = model_sha; self.model = DummyModel(); self.called = []
    def sha256_model(self): return self.model_sha
    def extract_scene(self, scene, split='val'):
        self.called.append((scene, split)); self.model(); self.model(); n = 4
        p = np.zeros((n, 57), dtype=np.float32); p[:, 0] = .75; p[:, 1] = .25
        return dict(point_id=np.arange(n, dtype=np.int64), coord=np.zeros((n, 3), np.float32),
            feat=np.ones((n, 256), np.float32), prob=p,
            timings=dict(fragments=2), checks=dict(query_gt_loaded=False, same_forward=True, amp=False,
            point_id_is_raw_row=True, raw_points=n, scene_seed=self.seed, min_point_visits=1,
            max_point_visits=2, original_mapping='identity'))


class FakeAdapter:
    def predict_scene(self, scene, query, selection, models, op, tensor, terminal, device):
        p = query['prob']; probs = np.ascontiguousarray(np.stack([p]*5)); pred = probs.argmax(2).astype(np.uint8)
        return probs, pred, dict(invalid_feature_count=0, source_model_forward_executed=False,
                                 query_labels_read=False), {}


class WorkerTests(unittest.TestCase):
    def test_01_support_authorization_and_alignment(self):
        source, bank, manifest = support()
        labels, rooms, counts = M.support_arrays(source, bank, manifest)
        self.assertEqual(len(labels), 114); self.assertEqual(len(np.unique(rooms)), 2)
        np.testing.assert_array_equal(counts, np.full(57, 2))
        broken = dict(bank, feat=bank['feat'].copy()); broken['feat'][0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'row identity'): M.support_arrays(source, broken, manifest)
        manifest['allowed_labels_by_scene']['scene9000_00'] = [1]
        with self.assertRaisesRegex(ValueError, 'unauthorized'): M.support_arrays(source, bank, manifest)

    def test_02_fold_system_matches_public_fit_all_variants(self):
        source, bank, manifest = support(); labels, rooms, _ = M.support_arrays(source, bank, manifest)
        W = OP.make_projection(); prepared = OP.prepare_support(source['feat'], labels, rooms, W)
        room = rooms[0]; keep = rooms != room; target = OP._device('cpu')
        for variant in M.VARIANTS:
            with self.subTest(variant=variant), torch.no_grad():
                h, projection = OP._prepare_tensors(prepared, variant, target)
                gram, rhs, trace, weights = OP._systems(h, labels, rooms, keep)
                np.testing.assert_array_equal(weights, OP.training_weights(labels[keep], rooms[keep]))
                self.assertEqual(int(keep.sum()), 57)
                for ridge, _ in M.RIDGES:
                    B, penalty, residual = OP._solve(gram, rhs, trace, ridge)
                    public = OP.fit(prepared, variant, ridge, exclude_room=room, device='cpu')
                    np.testing.assert_allclose(B.numpy(), public['coefficients'].numpy(), rtol=1e-12, atol=1e-12)
                    self.assertAlmostEqual(penalty, public['lambda'], places=13)
                    self.assertLessEqual(residual, 1e-8)
                    state = dict(coefficients=B, W=projection, variant=variant)
                    actual = OP.predict_scores(source['feat'][~keep], state, device='cpu')
                    indices = torch.as_tensor(np.flatnonzero(~keep), dtype=torch.long)
                    np.testing.assert_allclose(actual, (h.index_select(0, indices) @ B).numpy(), rtol=1e-12, atol=1e-12)

    def test_03_selection_real_counts_and_alpha_rules(self):
        source, bank, manifest = support(); labels, rooms, _ = M.support_arrays(source, bank, manifest)
        W = OP.make_projection()
        with tempfile.TemporaryDirectory() as folder:
            term = M.Terminal(Path(folder), 'select', M.SEEDS[0], 3)
            chosen, oof, models = M.run_selection(source, labels, rooms, W, OP, CAL, term, device='cpu')
            self.assertEqual(term.temperature_fit_count, 9)
            self.assertEqual(term.fit_count, 18+1+sum(bool(models[v+'_fitted']) for v in M.VARIANTS))
            self.assertEqual(len(term.cost['solve_events']), 18)
            self.assertEqual(len(term.cost['temperature_events']), 9)
            for variant in M.VARIANTS:
                self.assertEqual(len(chosen['variants'][variant]['grid']), 13)
                for _, suffix in M.RIDGES:
                    self.assertEqual(oof[variant+'_score_'+suffix].shape, (114, 57))
            with mock.patch.object(M, 'PROJECTION_SHA', OP.projection_sha256(W)):
                chosen['projection_sha256'] = M.PROJECTION_SHA
                M.validate_models(chosen, models, CAL_WORKER)
            self.assertEqual(models['zero_B'].shape, (512, 57))
        # An exact calibrated baseline chooses alpha zero and carries no lambda or temperature.
        p = np.full((114, 57), 1./57, np.float64)
        scores = {ridge: np.zeros((114, 57), np.float64) for ridge, _ in M.RIDGES}
        zero = CAL.calibrate_select(p, scores, labels, rooms)
        self.assertEqual((zero['alpha'], zero['lambda_rel'], zero['temperature']), (0., None, None))
        self.assertEqual(zero['oof_prob'].tobytes(), p.tobytes())
        directed = np.full((114, 57), -2., np.float64); directed[np.arange(114), labels] = 2.
        positive = CAL.calibrate_select(p, {r: directed for r, _ in M.RIDGES}, labels, rooms)
        self.assertGreater(positive['alpha'], 0.)

    def test_04_both_seeds_stream_predictions_without_fit(self):
        for seed in M.SEEDS:
            with self.subTest(seed=seed), tempfile.TemporaryDirectory() as folder:
                root = Path(folder); out = root/'out'; out.mkdir(); scene = 'scene1000_00'
                row = geometry(root/'data', scene, 4); identity = ledger()['registrations']['5']
                extractor = FakeExtractor(seed, identity['model_state_sha256'])
                term = M.Terminal(out, 'full', seed, 5); io = types.SimpleNamespace(stable_seed=lambda s, split, name: s)
                with mock.patch.object(OP, 'fit', side_effect=AssertionError('query fit')):
                    records = M.scene_loop(out, [row], extractor, io, seed, {}, {}, FakeAdapter(), OP, torch, term, identity, 'cpu')
                self.assertEqual(extractor.called, [(scene, 'val')]); self.assertEqual(term.forward_completed, 2)
                self.assertEqual(term.fit_count, 0); self.assertEqual(term.temperature_fit_count, 0)
                self.assertEqual(records[0]['points'], 4)
                checks = M.read_json(out/('checks_'+scene+'.json'))
                self.assertFalse(checks['adapter_checks']['source_model_forward_executed'])
                self.assertTrue(checks['source_model_forward_executed'])
                self.assertFalse(checks['query_labels_read']); self.assertFalse(checks['full_probability_saved'])
                self.assertEqual(set(checks['probability_sha256']), set(M.BRANCHES))
                self.assertEqual(set(p.name for p in out.iterdir()), {'progress.json', 'predictions_'+scene+'.npz',
                    'sample_'+scene+'.npz', 'checks_'+scene+'.json'})
                with np.load(out/('predictions_'+scene+'.npz'), allow_pickle=False) as pred:
                    self.assertTrue(np.all(pred['pred'] == 0))

    def test_05_ledger_regis_mismatch_runtime_and_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            core_before = os.environ.get('RANDOM_DISCRIMINANT_CORE_PATH')
            actual_random, actual_calibration = M.load_cores(RANDOM, CALIBRATION)
            self.assertEqual(os.environ.get('RANDOM_DISCRIMINANT_CORE_PATH'), core_before)
            self.assertEqual(actual_random.projection_sha256(actual_random.make_projection()),
                             actual_calibration.projection_sha256(actual_calibration.make_projection()))
            root = Path(folder); out = root/'out'; out.mkdir()
            term = M.Terminal(out, 'select', M.SEEDS[0], 3); before = random.getstate(); np_before = np.random.get_state()
            torch_before = torch.get_rng_state().clone()
            with self.assertRaisesRegex(ValueError, 'injected'):
                with M.preserve_runtime(torch, term, 'cpu'):
                    random.random(); np.random.random(); torch.rand(1); raise ValueError('injected')
            self.assertEqual(random.getstate(), before); np.testing.assert_array_equal(np.random.get_state()[1], np_before[1])
            self.assertTrue(torch.equal(torch.get_rng_state(), torch_before))
            data = ledger(); path = root/'ledger.json'; M.write_json(path, data); expected = M.sha(path)
            three = M.source_identity(path, expected, 3); five = M.source_identity(path, expected, 5)
            self.assertEqual((three['regis'], five['regis']), (3, 5))
            self.assertNotEqual(three['model_state_sha256'], five['model_state_sha256'])
            with self.assertRaisesRegex(ValueError, 'SHA mismatch'): M.source_identity(path, 'f'*64, 3)
            wrong = ledger(); wrong['registrations']['5']['regis'] = 3
            wrong_path = root/'wrong.json'; M.write_json(wrong_path, wrong)
            with self.assertRaisesRegex(ValueError, 'registration identity'):
                M.source_identity(wrong_path, M.sha(wrong_path), 3)
            inputs = dict(config=three['config_sha256'], checkpoint=three['checkpoint_sha256'],
                registration=three['registration_sha256'], source_ledger=expected, regis=3,
                protocol=three['protocol_sha256'], extractor=M.EXTRACTOR_SHA, cache_worker=M.CACHE_WORKER_SHA,
                reference_plan=M.GEOMETRY_REFERENCE_SHA)
            seal = dict(schema_version=1, status='sealed', stage='full', inputs=inputs,
                        files={name: '0'*64 for name in M.SUPPORT_FILES}, query_labels_read=False, same_pass=True)
            M.write_json(root/'support_seal.json', seal); digest = M.sha(root/'support_seal.json')
            with self.assertRaisesRegex(ValueError, 'support seal identity'):
                M.support_identity(root, digest, five, REF, term.check, False)
            self.assertEqual(M.BUDGETS['select'], (600, 630)); self.assertEqual(M.BUDGETS['smoke'], (300, 330))
            self.assertEqual(M.BUDGETS['full'], (10800, 10830))
            parser = M.parser(); args = ['--stage', 'select', '--regis', '3']
            for action in parser._actions:
                if action.required and action.dest not in ('stage', 'regis'):
                    args.extend([action.option_strings[0], str(root/action.dest)])
            parsed = parser.parse_args(args); self.assertEqual(parsed.seed, M.SEEDS[0]); self.assertIsNone(parsed.selection_dir)
            args[args.index('--out-dir')+1] = str(root)
            with self.assertRaisesRegex(ValueError, 'fresh output'): M.main(args)


if __name__ == '__main__':
    unittest.main(verbosity=2)
