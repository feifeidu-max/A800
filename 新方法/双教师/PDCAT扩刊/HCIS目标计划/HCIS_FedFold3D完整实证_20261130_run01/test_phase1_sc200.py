"""CPU-only synthetic regressions: python -I -B test_phase1_sc200.py."""
import importlib.util
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = load('phase1_sc200')
F = load('foundation_personalization')


class Phase1Tests(unittest.TestCase):
    def test_fragment_mean_restores_axis_and_matches_sparse_support(self):
        selected = np.array([4, 0, 2], dtype=np.int64)
        full, sparse = P.FragmentMean(5), P.FragmentMean(5, selected)
        for index, vals in (([3, 0, 1], [31, 11, 21]), ([4, 2, 0], [51, 41, 13])):
            index = np.asarray(index)
            x = np.repeat(np.asarray(vals, dtype=np.float32)[:, None], P.D, axis=1)
            for acc in (full, sparse):
                take, position = acc.map(index)
                acc.add(index, position, x if take is None else x[take])
        f, meta = full.finish()
        s, support_meta = sparse.finish()
        np.testing.assert_array_equal(f[:, 0], [12, 21, 41, 31, 51])
        self.assertTrue(P.same_bytes(f[selected], s))
        self.assertEqual(meta, support_meta)
        self.assertEqual(meta, dict(fragments=2, min_point_visits=1, max_point_visits=2,
                                    original_mapping='identity'))

    def test_bad_fragment_indices_and_incomplete_raw_coverage_fail(self):
        acc = P.FragmentMean(4, np.array([1], dtype=np.int64))
        for rows in ([0, 0], [0, 4], [-1, 2], [1.5]):
            with self.assertRaisesRegex(ValueError, 'invalid raw row'):
                acc.map(np.asarray(rows))
        index = np.array([1, 3])
        _, dest = acc.map(index)
        acc.add(index, dest, np.zeros((1, P.D), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, 'did not cover'):
            acc.finish()

    def test_raw_sgca_equals_foundation_equations(self):
        rng = np.random.default_rng(417)
        bank = dict(feat=rng.normal(size=(9, 6)).astype(np.float32),
                    label=np.array([0, 0, 1, 1, 2, 2, 2, 1, 0]),
                    room=np.array(['a', 'a', 'b', 'c', 'b', 'b', 'c', 'c', 'd']))
        weight, report = P.fit_raw_sgca(bank, 3)
        expected, _ = F.solve(F.stats(bank['feat'].astype(np.float64), bank['label'], bank['room'], 3))
        np.testing.assert_array_equal(weight, expected)
        features = rng.normal(size=(13, 6)).astype(np.float32)
        labels = P.raw_labels(features, weight, batch_size=4)
        self.assertEqual(labels.dtype, np.uint8)
        np.testing.assert_array_equal(labels, (features.astype(np.float64) @ expected).argmax(1))
        self.assertFalse(report['fusion'])
        with self.assertRaisesRegex(ValueError, 'every target class'):
            P.fit_raw_sgca(bank, 4)

    def test_exact_geometry_whitelist_and_foundation_seal(self):
        u = np.array(['scene0001_00', 'scene0002_00'])
        points = np.tile(np.array([0, 2, 4], dtype=np.int64), 2)
        site = {s: dict(room=s[:9], raw_points=5, allowed_classes=[0, 1, 2]) for s in u}
        ref = dict(scene=np.repeat(u, 3), point_id=points,
                   label=np.tile(np.arange(3, dtype=np.int64), 2), room=np.repeat([s[:9] for s in u], 3))
        opens, selected_seeds = [], []

        class FakeExtractor:
            torch, model = None, None

            def scene(self, arrays, seed, selected):
                selected_seeds.append(seed)
                self_keys = set(arrays)
                if self_keys != set(P.GEOMETRY):
                    raise AssertionError(self_keys)
                return np.pad(arrays['coord'][selected], ((0, 0), (0, P.D - 3))), dict(fragments=1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source, out = root / 'data', root / 'result'
            out.mkdir()
            coords = []
            for i, s in enumerate(u):
                scene = source / 'train' / s
                scene.mkdir(parents=True)
                x = np.arange(15, dtype=np.float32).reshape(5, 3) + 100 * i
                coords.append(x[points[:3]])
                for name, a in dict(coord=x, normal=x, color=np.zeros_like(x, dtype=np.uint8)).items():
                    np.save(scene / (name + '.npy'), a)
                (scene / 'segment200.npy').write_bytes(b'must not be opened')
            ref['coord'] = np.concatenate(coords)
            tags = dict(dataset='sc200', key=P.KEY, shot=5, regis=1, config_sha256=P.CONFIG_SHA,
                        checkpoint_sha256=P.CHECKPOINT_SHA, support_sha256=P.REGISTRATION_SHA)
            original_load = np.load

            def observe_load(f, *args, **kwargs):
                if hasattr(f, 'name'):
                    opens.append(Path(f.name).name)
                return original_load(f, *args, **kwargs)

            with patch.multiple(P, N_SUPPORT=6, N_SCANS=2, N_ROOMS=2, BASE=1, CLASSES=3,
                                PAIRED_KEY_SHA=P.json_sha(P.keys(ref)),
                                geometry=partial(P.geometry, root=source)), \
                    patch.object(P, 'backbone_sha', return_value=P.BACKBONE_SHA), \
                    patch.object(np, 'load', side_effect=observe_load), patch.object(F, 'USER_ROOT', root):
                P.run_support(out, FakeExtractor(), ref, site, tags, P.BACKBONE_SHA, {})
                self.assertEqual(opens, ['coord.npy', 'color.npy', 'normal.npy'] * 2)
                self.assertEqual(selected_seeds, [P.stable_seed('train', s) for s in u])
                bank, _, reg = F.load_support(out, 'sc200', 5, 1, P.SEED, 3, P.BACKBONE_SHA)
                self.assertEqual(P.keys(bank), P.keys(ref))
                np.testing.assert_array_equal(bank['feat'][:, :3], ref['coord'])
                self.assertEqual(reg['registration_sha256'], P.REGISTRATION_SHA)
                with self.assertRaises(FileExistsError):
                    P.save_json(out, 'seal.json', {})
                with (out / 'bank.npz').open('ab') as stream:
                    stream.write(b'tamper')
                with self.assertRaisesRegex(ValueError, 'changed sealed input'):
                    F.load_support(out, 'sc200', 5, 1, P.SEED, 3, P.BACKBONE_SHA)

    def test_query_writes_unfused_argmax_in_geometry_order(self):
        scene = 'scene0042_04'
        raw = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32)
        weight = np.eye(P.D, 3)

        class FakeExtractor:
            torch, model = None, None

            def scene(self, arrays, seed):
                if seed != P.stable_seed('val', scene) or set(arrays) != set(P.GEOMETRY):
                    raise AssertionError('wrong seed or input fields')
                return np.pad(arrays['coord'], ((0, 0), (0, P.D - 3))), dict(fragments=1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            directory, out = root / 'val' / scene, root / 'result'
            directory.mkdir(parents=True)
            out.mkdir()
            meta = {}
            for k in P.GEOMETRY:
                p = directory / (k + '.npy')
                np.save(p, raw if k != 'color' else raw.astype(np.uint8))
                meta[k] = dict(bytes=p.stat().st_size, sha256=P.file_sha(p))
            (directory / 'segment200.npy').write_bytes(b'not a query input')
            rows = {scene: dict(points=len(raw), geometry=meta)}
            with patch.object(P, 'geometry', partial(P.geometry, root=root)), \
                    patch.object(P, 'backbone_sha', return_value=P.BACKBONE_SHA):
                seal = P.run_query(out, FakeExtractor(), rows, weight, {'fusion': False}, {}, P.BACKBONE_SHA, {})
            path = out / 'predictions' / (scene + '.npy')
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), np.array([0, 2, 1], dtype=np.uint8))
            self.assertEqual(seal['files'][f'predictions/{path.name}'], P.file_sha(path))
            self.assertFalse(seal['extra']['query_gt_loaded'])
            self.assertFalse(seal['extra']['full_query_inventory'])
            meta['coord']['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'query geometry identity mismatch'):
                P.geometry('val', scene, len(raw), meta, root=root)


if __name__ == '__main__':
    unittest.main()
