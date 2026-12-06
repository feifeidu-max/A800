#!/usr/bin/env python3
"""Synthetic-only contract tests for both adapters. All scenes are in TemporaryDirectory."""

import sys

if not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit('Invoke with Python -I -B.')

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_test_dual_scpp_adapter', HERE / 'evaluate_multihead_dual_scpp.py')
DUAL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DUAL)
E = DUAL.load_engine()
C = E.load_core()
np = C.np


def json_file(path, data):
    payload = C.json_bytes(data)
    path.write_bytes(payload)
    return C.sha(payload)


class AdapterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / 'out'
        self.scratch = self.root / 'scratch'
        self.scratch.mkdir()
        self.axes = {'sc200': [('scene0000_00', 5), ('scene0001_00', 4)],
                     'scpp': [('0000000001', 5), ('0000000002', 4)]}
        targets = {'sc200': ([23, 48, -1, 199, 8], [65, 23, 118, -1]),
                   'scpp': ([0, 17, -1, 99, 2], [76, 0, 70, -1])}
        self.labels = {'sc200': ([0, 12, 0, 0, 1], [56, 0, 14, 0]), 'scpp': ([0, 12, 0, 0, 1], [29, 0, 8, 0])}
        self.datasets = {}
        for key, ds in C.DATASETS.items():
            axes = self.axes[key]
            root = self.root / (key + '_synthetic')
            records = []
            for i, ((scene, n), labels) in enumerate(zip(axes, targets[key])):
                path = root / 'val' / scene / ds.label_file
                path.parent.mkdir(parents=True)
                raw = np.asarray(labels, dtype=np.int32)
                if key == 'scpp' and i == 0:
                    raw = np.stack([raw, np.full(n, 999)], axis=1)
                np.save(path, raw, allow_pickle=False)
                records.append((scene, C.sha(path.read_bytes()), 3))
            self.datasets[key] = replace(ds, root=root, scene_count=2, points=9, valid_points=6,
                                         axes_sha256=C.axes_sha(axes),
                                         gt_inventory_sha256=C.axes_sha(records) if key == 'scpp' else None)

    def phase(self, name, ds_key='sc200', reg=1, *, branches=None, alter=None, mutate=None, weights=None):
        root = self.root / name
        directory = root / 'predictions'
        directory.mkdir(parents=True)
        ds, pin = self.datasets[ds_key], E.PINS[ds_key]
        key = f'{ds_key}_k5_r{reg}'
        support_sha = C.sha(('support_' + key).encode('ascii'))
        registration, paired = E.REGISTRATIONS[key]
        # Read local source definitions via AST only. No GPU worker imports or worker invocations.
        import ast
        tree = ast.parse((HERE / f'phase1_{ds_key}.py').read_bytes())
        source = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'SOURCE_SHA' for t in node.targets))
        inputs = dict(dataset=ds_key, key=key, shot=5, regis=reg, config_sha256=pin.config,
                      checkpoint_sha256=pin.checkpoint, source_sha256=source, support_sha256=registration,
                      paired_key_sha256=paired, support_seal_sha256=support_sha,
                      teacher_control='frozen_exact_phase1_backbone_only')
        if ds_key == 'sc200':
            inputs['query_manifest_sha256'] = C.SC200_MANIFEST
        else:
            inputs.update(query_inventory_sha256=C.SCPP_GEOMETRY, source_ledger_sha256=C.MATRIX_LEDGER)
        docs, files = [], {}
        for i, (scene, n) in enumerate(self.axes[ds_key]):
            labels = np.array(self.labels[ds_key][i], dtype=np.uint8)
            if branches is not None:
                labels = np.repeat(labels[None, :], 5, axis=0)
                labels[-1] = 0
            if mutate is not None and i == 1:
                labels = mutate(labels)
            path = directory / (scene + '.npy')
            np.save(path, labels, allow_pickle=False)
            digest = C.sha(path.read_bytes())
            files['predictions/' + path.name] = digest
            row = dict(scene=scene, points=n, argmax_sha256=C.sha(labels.tobytes(order='C')), fragments=1,
                       min_point_visits=1, max_point_visits=1, original_mapping='identity' if ds_key == 'sc200' else 'inverse',
                       scene_seed=int(E.canonical_sha(C, [C.SEED, 'val', scene])[:8], 16))
            if ds_key == 'sc200':
                row['sha256'] = digest
            else:
                row.update(inverse_sha256='2' * 64, representatives=n - 1, raw_points=n)
            docs.append(row)
        runtime = dict(worker_sha256=pin.worker, amp=False, tf32=False, source_classes=12)
        extra = dict(model_state_sha256=pin.state, source_head_used=False, query_gt_loaded=False,
                     train_segment_loaded=False, class_order='base_first', label_dtype='uint8', full_query_inventory=True,
                     raw_sgca=dict(ridge_relative=0.01, lambda_absolute=1e-4, relative_solve_residual=1e-12,
                                  fusion=False, intercept=False, score=pin.readout_rule), scenes=docs)
        if ds_key == 'sc200':
            runtime.update(backbone_state_sha256=pin.state, only_geometry_files=E.GEOMETRY, query_gt_loaded=False,
                           train_segment_loaded=False, source_head_executed=False, phase1_test_crop=None,
                           voxel_size_m=0.02, readout_task_classes=ds.classes)
            extra['label_shape'] = 'one local index per original point'
        else:
            runtime.update(geometry_files=E.GEOMETRY, target_classes=ds.classes, source_head_used=False,
                           inverse_grid_m=0.01, test_grid_m=0.02, max_fragment_points=102400)
            extra.update(reconstruction='native 1 cm inverse only', class_names=list(ds.class_names), raw_class_ids=list(ds.raw_ids))
        files['runtime.json'] = json_file(root / 'runtime.json', runtime)
        W = np.zeros((256, ds.classes), dtype=np.float64) if weights is None else weights
        path = root / 'raw_sgca.npz'
        np.savez(path, W=W)
        files['raw_sgca.npz'] = C.sha(path.read_bytes())
        seal = dict(schema_version=1, status='complete', stage='query', key=key, seed=C.SEED,
                    inputs=inputs, files=files, extra=extra)
        if branches is not None:
            seal['schema'] = E.FIVE_QUERY
            extra.update(label_shape=E.FIVE_LAYOUT, branches=branches, wrapper_sha256='3' * 64)
        if alter is not None:
            alter(seal)
        return root, json_file(root / 'seal.json', seal), support_sha

    def five_profile(self, key, names):
        path = self.root / 'five_profile.json'
        return path, json_file(path, dict(schema=E.FIVE_PROFILE, scopes={key: dict(branches=names, wrapper_sha256='3' * 64)}))

    def dual(self, reg, branches, *, alter=None):
        key = f'dualteacher_scpp_k5_r{reg}'
        root = self.root / key
        pdir = root / 'predictions'
        pdir.mkdir(parents=True)
        ds = self.datasets['scpp']
        cfg, ckpt, registration, state = DUAL.PINS[key]
        support = C.sha(('dual_support_' + key).encode('ascii'))
        rows = []
        for i, (scene, n) in enumerate(self.axes['scpp']):
            labels = np.array(self.labels['scpp'][i], dtype='u1')
            blob = np.repeat(labels[None, :], len(branches), axis=0).tobytes()
            (pdir / (scene + '.bin')).write_bytes(blob)
            rows.append(dict(scene=scene, points=n, sha256=C.sha(blob), representatives=n,
                             inverse_sha256_le_int64='4' * 64))
        doc = dict(schema=C.MATRIX_SEAL, status='sealed', model_family='dualteacher', dataset=ds.name, dataset_key='scpp',
                   scope=key, checkpoint_sha256=ckpt, config_sha256=cfg, registration_sha256=registration,
                   model_state_sha256=state, support_seal_sha256=support, source_ledger_sha256=DUAL.DUAL_LEDGER_SHA256,
                   manifest_sha256=C.SCPP_REPORT, geometry_inventory_sha256=C.SCPP_GEOMETRY,
                   extractor_sha256=DUAL.EXTRACTOR_SHA256, script_sha256=DUAL.MATRIX_WORKER_SHA256,
                   core_script_sha256=C.SC200_WORKER, class_order_sha256=C.sha(C.json_bytes(ds.class_names)),
                   axes_sha256=ds.axes_sha256, branches=branches, layout='uint8 C-order B x N',
                   point_order='original raw NPY rows', inverse_rule='official inverse on labels only', shot=5, seed=C.SEED,
                   registration=reg, num_classes=ds.classes, total_points=ds.points, prediction_bytes=len(branches) * ds.points,
                   geometry_paths_verified=ds.scene_count*3, features_or_scores_written=False, query_labels_read=False,
                   evaluation_performed=False, extra_branch_parameters={b: {} for b in branches[len(C.MATRIX_BRANCHES):]},
                   input_candidate_sha256={'/fake/query_multihead_dual_scpp.py': DUAL.DUAL_WORKER_SHA256},
                   runtime=dict(readout_device='CPU FP64', network_isolated=True), class_names=list(ds.class_names),
                   raw_class_ids=list(ds.raw_ids), rows=rows)
        if alter is not None:
            alter(doc)
        return (root, json_file(root / 'prediction_seal.json', doc)), (key, dict(
            config_sha256=cfg, checkpoint_sha256=ckpt, support_seal_sha256=support, branches=branches))

    def dual_profile(self, *entries):
        path = self.root / 'dual_profile.json'
        return path, json_file(path, dict(schema=DUAL.PROFILE_SCHEMA, scopes=dict(entries)))

    def phase_eval(self, sources, **kw):
        return E.evaluate(C, sources, self.out, self.scratch, datasets=self.datasets, **kw)

    def dual_eval(self, sources, **kw):
        return DUAL.evaluate(E, C, sources, self.out, self.scratch, datasets=self.datasets, **kw)

    def rejects_before_gt(self, expected, invoke):
        with patch.object(C, 'read_target', side_effect=AssertionError('touched GT before the barrier')) as trap:
            with self.assertRaisesRegex(ValueError, expected):
                invoke()
            trap.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_phase1_combined_stage_and_scores_on_native_formats(self):
        a, b = self.phase('a'), self.phase('b', 'scpp', 4)
        timeline = []
        stage, read = E.stage_query, C.read_target

        def snapshot(c, case, out):
            stage(c, case, out)
            timeline.append(('preflight', case.run.dataset.key))

        def target(ds, scene, n):
            timeline.append(('gt', ds.key))
            return read(ds, scene, n)

        with patch.object(E, 'stage_query', snapshot), patch.object(C, 'read_target', target):
            seal_sha = self.phase_eval([a, b])
        self.assertEqual(timeline, [('preflight', 'sc200'), ('preflight', 'scpp'), ('gt', 'sc200'),
                                    ('gt', 'sc200'), ('gt', 'scpp'), ('gt', 'scpp')])
        report = json.loads((self.out / 'eval.json').read_bytes())
        self.assertEqual(report['gt_files_opened'], 4)
        self.assertEqual([r['scores']['raw_sgca']['accuracy'] for r in report['runs']], [100, 100])
        seal = (self.out / 'evaluation_seal.json').read_bytes()
        self.assertEqual(C.sha(seal), seal_sha)
        for name, sha in json.loads(seal)['files'].items():
            self.assertEqual(C.sha((self.out / name).read_bytes()), sha)
        self.assertEqual(json.loads(seal)['inputs'][1]['config_sha256'], E.PINS['scpp'].config)

    def test_phase1_corrupt_last_file_barrier(self):
        a, b = self.phase('a'), self.phase('b', 'scpp')
        path = b[0] / 'predictions' / (self.axes['scpp'][-1][0] + '.npy')
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        self.rejects_before_gt('SHA-256 mismatch', lambda: self.phase_eval([a, b]))

    def test_phase1_resealed_wrong_dtype_shape_range_and_argmax(self):
        for i, (mutate, alter, error) in enumerate([
            (lambda a: a.astype(np.int8), None, 'NPY shape, dtype'),
            (lambda a: a[:, None], None, 'NPY shape, dtype'),
            (lambda a: np.full_like(a, 30), None, 'out-of-range'),
            (None, lambda d: d['extra']['scenes'][-1].update(argmax_sha256='f'*64), 'argmax payload'),
        ]):
            with self.subTest(i=i):
                case = self.phase('bad' + str(i), 'scpp', mutate=mutate, alter=alter)
                self.rejects_before_gt(error, lambda: self.phase_eval([case]))

    def test_phase1_config_support_runtime_and_axis_are_bound(self):
        a = self.phase('a')
        self.rejects_before_gt('SHA-256 mismatch', lambda: self.phase_eval([(a[0], '9'*64, a[2])]))
        self.rejects_before_gt('support seal binding differs', lambda: self.phase_eval([(a[0], a[1], '9'*64)]))
        b = self.phase('b', 'scpp', alter=lambda d: d['inputs'].update(config_sha256=E.PINS['sc200'].config))
        self.rejects_before_gt('config, checkpoint', lambda: self.phase_eval([b]))
        b = self.phase('c', 'scpp', alter=lambda d: d['extra']['scenes'].reverse())
        self.rejects_before_gt('ordered raw scene axes', lambda: self.phase_eval([b]))
        runtime = a[0] / 'runtime.json'
        raw = json.loads(runtime.read_bytes())
        raw['worker_sha256'] = '8'*64
        seal = json.loads((a[0] / 'seal.json').read_bytes())
        seal['files']['runtime.json'] = json_file(runtime, raw)
        a = a[0], json_file(a[0] / 'seal.json', seal), a[2]
        self.rejects_before_gt('runtime worker', lambda: self.phase_eval([a]))

    def test_weight_sidecar_is_preflighted(self):
        a = self.phase('a', weights=np.zeros((57, 256), np.float64))
        self.rejects_before_gt('weight shape', lambda: self.phase_eval([a]))
        b = self.phase('b', weights=np.full((256, 57), np.nan))
        self.rejects_before_gt('non-finite Phase1 weights', lambda: self.phase_eval([b]))

    def test_explicit_fivehead_schema_and_profile_order(self):
        names = ['raw_sgca', 't1', 't2', 't3', 't4']
        a = self.phase('five', branches=names)
        self.rejects_before_gt('requires an independent profile', lambda: self.phase_eval([a]))
        wrong = self.five_profile('sc200_k5_r1', [names[0], *reversed(names[1:])])
        self.rejects_before_gt('seal branch order', lambda: self.phase_eval([a], profile=wrong))
        correct = self.five_profile('sc200_k5_r1', names)
        self.phase_eval([a], profile=correct)
        report = json.loads((self.out / 'eval.json').read_bytes())
        self.assertEqual(report['runs'][0]['branches'], names)
        self.assertEqual(report['runs'][0]['scores']['raw_sgca']['accuracy'], 100)
        with np.load(self.out / 'confusion.npz', allow_pickle=False) as z:
            self.assertEqual(z['run_001'].shape, (5, 57, 57))

    def test_dual_r1_and_r5_share_one_gt_read_and_require_profile(self):
        arms = [*C.MATRIX_BRANCHES, 'e3__a', 'e5__a']
        r1, p1 = self.dual(1, arms)
        r5, p5 = self.dual(5, arms)
        partial = self.dual_profile(p1)
        self.rejects_before_gt('scope missing', lambda: self.dual_eval([r1, r5], profile=partial))
        profile = self.dual_profile(p1, p5)
        self.rejects_before_gt('SHA-256 mismatch', lambda: self.dual_eval([r1, r5], profile=(profile[0], '1'*64)))
        with patch.object(C, 'read_target', wraps=C.read_target) as spy:
            self.dual_eval([r1, r5], profile=profile)
            self.assertEqual(spy.call_count, 2)
        report = json.loads((self.out / 'eval.json').read_bytes())
        self.assertEqual(report['profile_sha256'], profile[1])
        self.assertEqual([r['scope'] for r in report['runs']], [p1[0], p5[0]])
        self.assertEqual(report['runs'][1]['scores']['e5__a']['accuracy'], 100)

    def test_dual_last_file_and_foreign_checkpoint_rejected_before_gt(self):
        arms = [*C.MATRIX_BRANCHES, 'e3__a', 'e5__a']
        a, p1 = self.dual(1, arms)
        b, p2 = self.dual(2, arms, alter=lambda d: d.update(checkpoint_sha256=C.CHECKPOINTS['hop3d', 'scpp'][1]))
        profile = self.dual_profile(p1, p2)
        self.rejects_before_gt('config, support, ordered branches', lambda: self.dual_eval([a, b], profile=profile))
        b, p3 = self.dual(3, arms)
        profile = self.dual_profile(p1, p3)
        path = b[0] / 'predictions' / (self.axes['scpp'][-1][0] + '.bin')
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        self.rejects_before_gt('prediction file SHA-256 mismatch', lambda: self.dual_eval([a, b], profile=profile))

    def test_locked_core_bytes_are_verified_before_module_execution(self):
        fake = self.root / 'evaluate_multihead_matrix.py'
        fake.write_text("raise AssertionError('must not execute')", encoding='ascii')
        with self.assertRaisesRegex(ValueError, 'Locked source SHA-256 mismatch'):
            E.load_pinned(fake, E.CORE_SHA256, '_test_untrusted_locked_core')
        self.assertEqual(C.sha((HERE / 'evaluate_multihead_matrix.py').read_bytes()), E.CORE_SHA256)


if __name__ == '__main__':
    unittest.main(verbosity=2)
