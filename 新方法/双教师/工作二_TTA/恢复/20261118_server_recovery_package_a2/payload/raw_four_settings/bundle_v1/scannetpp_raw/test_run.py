"""Synthetic stage tests; no real data, checkpoint, SSH, or GPU."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np


def load(name):
    path = Path(__file__).with_name(name + '.py')
    spec = importlib.util.spec_from_file_location('synthetic_' + name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run = load('run')
op = load('operators')
support = load('support')


class Common:
    @staticmethod
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    @staticmethod
    def write_json(path, value):
        Path(path).write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding='utf-8')

    @staticmethod
    def read_json(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    @staticmethod
    def write_npz(path, arrays):
        np.savez(str(path), **arrays)

    @staticmethod
    def input_identity(ctx):
        return dict(key=ctx['key'], source='synthetic', shot=ctx['entry']['shot'])

    def seal_result(self, ctx, files, extra):
        result = dict(schema_version=1, status='complete', stage=ctx['stage'], key=ctx['key'],
                      seed=ctx['seed'], inputs=self.input_identity(ctx),
                      files={name: self.sha(ctx['out'] / name) for name in files}, extra=extra)
        self.write_json(ctx['out'] / 'seal.json', result)
        return result

    def verify_seal(self, folder, digest):
        path = Path(folder) / 'seal.json'
        run.need(self.sha(path) == digest, 'seal digest')
        seal = self.read_json(path)
        for name, value in seal['files'].items():
            run.need(self.sha(Path(folder) / name) == value, 'member digest')
        return seal


class Param:
    requires_grad = False


class Model:
    training = False
    def parameters(self):
        return [Param()]


class Extractor:
    def __init__(self, classes):
        self.classes = classes
        self.model = Model()
        self.state = 'a' * 64
        self.seen = []

    def sha256_model(self):
        return self.state

    def extract_scene(self, scene, split='val'):
        self.seen.append((scene, split))
        n = 19
        feat = np.ones((n, 256), dtype=np.float32)
        feat[1] = 0
        feat[2, 0] = np.nan
        p = np.full((n, self.classes), 1 / self.classes, dtype=np.float32)
        p[:, 0] = np.float32(0.5)
        p[:, 1:] = np.float32(0.5 / (self.classes - 1))
        return dict(point_id=np.arange(n, dtype=np.int64), feat=feat, prob=p,
                    checks=dict(same_forward=True, point_id_is_raw_row=True,
                                query_gt_loaded=False, raw_points=n))


class StageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.common = Common()
        self.ex = Extractor(3)
        self.original_extractor = run._extractor
        self.original_predict = op.predict_scores
        run._extractor = lambda ctx: (self.ex, lambda x: x)
        op.predict_scores = lambda x, b, device='cpu', batch_size=1024: self.original_predict(x, b, 'cpu', batch_size)
        geometry = {}
        for scene in ('query0', 'query1'):
            directory = self.root / 'data' / 'val' / scene
            directory.mkdir(parents=True)
            geometry[scene] = {}
            for name in ('coord', 'color', 'normal'):
                path = directory / (name + '.npy')
                np.save(str(path), np.zeros((19, 3), dtype=np.float32))
                geometry[scene][name] = dict(bytes=path.stat().st_size, sha256=self.common.sha(path))
        self.entry = dict(dataset='scpp', shot=1, regis=1, num_classes=3, num_base=1,
                          data_root=str(self.root / 'data'), query_scenes=['query0', 'query1'],
                          query_geometry=geometry)

    def tearDown(self):
        run._extractor = self.original_extractor
        op.predict_scores = self.original_predict
        self.tmp.cleanup()

    def ctx(self, stage):
        out = self.root / stage
        out.mkdir()
        return dict(entry=self.entry, key='scpp_k1_r1', root=self.root, out=out, stage=stage,
                    seed=20261106, physical_gpu=None if stage == 'select' else 1)

    def bank(self):
        y = np.repeat(np.arange(3), 8)
        n = len(y)
        x = np.ones((n, 256), dtype=np.float32) * 0.01
        x[np.arange(n), y] = 2
        return dict(scene=np.full(n, 'sceneA'), room=np.full(n, 'physicalA'),
                    point_id=np.tile(np.arange(8), 3).astype(np.int64),
                    coord=np.column_stack((np.tile(np.arange(8), 3), y, y)).astype(np.float32),
                    feat=x, label=y, p0=np.full((n, 3), 1 / 3, dtype=np.float32))

    def support_artifact(self):
        ctx = self.ctx('support')
        bank = self.bank()
        self.common.write_npz(ctx['out'] / 'bank.npz', bank)
        self.common.write_json(ctx['out'] / 'identity.json', dict(inputs=self.common.input_identity(ctx), model_state_sha256=self.ex.state))
        for name in ('plan.json', 'support_manifest.json'):
            self.common.write_json(ctx['out'] / name, {})
        seal = self.common.seal_result(ctx, ['bank.npz', 'identity.json', 'plan.json', 'support_manifest.json'],
                                       {'model_state_sha256': self.ex.state})
        return ctx, seal

    def select_artifact(self):
        prior, _ = self.support_artifact()
        ctx = self.ctx('select')
        args = SimpleNamespace(input_dir=str(prior['out']), input_seal_sha256=self.common.sha(prior['out'] / 'seal.json'))
        files, extra = run._select(ctx, args, run.Terminal(ctx), self.common, op, support)
        self.common.seal_result(ctx, files, extra)
        return ctx

    def test_selection_and_query_end_to_end(self):
        selected = self.select_artifact()
        summary = self.common.read_json(selected['out'] / 'selection.json')
        self.assertEqual(summary['fold_strategy'], 'authorized_support_point_split')
        self.assertEqual(summary['fit_count'], 6)
        self.assertEqual(summary['temperature_fit_count'], 3)
        self.assertNotIn('oof_prob', summary)
        with np.load(str(selected['out'] / 'oof.npz'), allow_pickle=False) as z:
            self.assertEqual(set(np.unique(z['fold_ids'])), {0, 1})
            self.assertEqual(z['score_001'].shape, (24, 3))
        query = self.ctx('query')
        args = SimpleNamespace(input_dir=str(selected['out']), input_seal_sha256=self.common.sha(selected['out'] / 'seal.json'))
        files, extra = run._query(query, args, run.Terminal(query), self.common, op)
        self.assertEqual(len(files), 6)
        self.assertEqual([x['scene'] for x in extra['scenes']], ['query0', 'query1'])
        self.assertEqual(self.ex.seen, [('query0', 'val'), ('query1', 'val')])
        for scene in ('query0', 'query1'):
            with np.load(str(query['out'] / 'predictions' / (scene + '.npz')), allow_pickle=False) as z:
                self.assertEqual(z['pred'].shape, (3, 19))
                self.assertEqual(z['pred'].dtype, np.int16)
                np.testing.assert_array_equal(z['point_id'], np.arange(19))
                np.testing.assert_array_equal(z['pred'][0], z['pred'][1])
                np.testing.assert_array_equal(z['pred'][0, 1:3], z['pred'][2, 1:3])
            checks = self.common.read_json(query['out'] / 'checks' / (scene + '.json'))
            self.assertEqual(checks['invalid_feature_count'], 2)
            self.assertFalse(checks['query_gt_loaded'])
            self.assertFalse(checks['full_probability_saved'])
            self.assertEqual(extra['scenes'][int(scene[-1])]['files']['predictions/' + scene + '.npz'],
                             self.common.sha(query['out'] / 'predictions' / (scene + '.npz')))

    def test_alpha_zero_is_exact(self):
        extracted = self.ex.extract_scene('query0')
        ids, pred, sample, checks = run._predict(extracted, 3, {'alpha': 0.0}, np.zeros((256, 3)), op, 'cpu')
        np.testing.assert_array_equal(pred[0], pred[2])
        self.assertEqual(sample['prob'][0].tobytes(), sample['prob'][2].tobytes())
        self.assertTrue(checks['alpha_zero_source_exact'])
        self.assertEqual(checks['source_sha256'], checks['raw_sha256'])

    def test_bad_query_input_rejected(self):
        extracted = self.ex.extract_scene('query0')
        extracted['checks']['query_gt_loaded'] = True
        with self.assertRaises(ValueError):
            run._query_arrays(extracted, 3)
        extracted['checks']['query_gt_loaded'] = False
        extracted['point_id'][0] = 4
        with self.assertRaises(ValueError):
            run._query_arrays(extracted, 3)
        extracted['point_id'][0] = 0
        extracted['prob'][0, 0] = np.nan
        with self.assertRaises(ValueError):
            run._query_arrays(extracted, 3)

    def test_seal_identity_and_tampering_rejected(self):
        prior, seal = self.support_artifact()
        ctx = self.ctx('select')
        args = SimpleNamespace(input_dir=str(prior['out']), input_seal_sha256=self.common.sha(prior['out'] / 'seal.json'))
        wrong = dict(ctx, key='other')
        with self.assertRaisesRegex(ValueError, 'identity'):
            run._verify_input(wrong, args, self.common, 'support')
        (prior['out'] / 'bank.npz').write_bytes(b'tamper')
        with self.assertRaisesRegex(ValueError, 'member digest'):
            run._verify_input(ctx, args, self.common, 'support')

    def test_geometry_tampering_rejected(self):
        ctx = self.ctx('query')
        run._geometry(ctx, 'query0', self.common)
        path = self.root / 'data' / 'val' / 'query0' / 'coord.npy'
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'geometry mismatch'):
            run._geometry(ctx, 'query0', self.common)

    def test_cli_gpu_and_fixed_input_seed(self):
        required = ['--manifest', 'x', '--manifest-sha256', 'a', '--key', 'scpp_k1_r1',
                    '--out-dir', 'x', '--stage', 'query', '--seed', '20261107']
        self.assertEqual(run.parser().parse_args(required + ['--gpu', '7']).gpu, 7)
        self.assertIsNone(run.parser().parse_args(required + ['--gpu', 'none']).gpu)
        prior, seal = self.support_artifact()
        seal['seed'] = 20261107
        (prior['out'] / 'seal.json').unlink()
        self.common.write_json(prior['out'] / 'seal.json', seal)
        ctx = self.ctx('select')
        args = SimpleNamespace(input_dir=str(prior['out']), input_seal_sha256=self.common.sha(prior['out'] / 'seal.json'))
        with self.assertRaisesRegex(ValueError, 'seed'):
            run._verify_input(ctx, args, self.common, 'support')

    def test_model_state_mismatch_stops_query(self):
        selected = self.select_artifact()
        self.ex.state = 'b' * 64
        ctx = self.ctx('query')
        args = SimpleNamespace(input_dir=str(selected['out']), input_seal_sha256=self.common.sha(selected['out'] / 'seal.json'))
        with self.assertRaisesRegex(ValueError, 'differs from support'):
            run._query(ctx, args, run.Terminal(ctx), self.common, op)
        self.assertEqual(self.ex.seen, [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
