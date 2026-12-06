#!/usr/bin/env python3
"""Offline 50-scene fixtures for the independent ScanNet++ streaming scorer."""

import sys

if not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit('Invoke with Python -I -B.')

from contextlib import redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ENTRY = Path(__file__).resolve().with_name('evaluate_scpp_stream_pair.py')
SPEC = importlib.util.spec_from_file_location('_test_scpp_stream_pair', ENTRY)
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)
C = A.load_core()
np = C.np


def write_json(path, doc):
    payload = C.json_bytes(doc)
    path.write_bytes(payload)
    return C.sha(payload)


class StreamPairTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.out = self.root / 'out'
        self.scratch = self.root / 'scratch'
        self.scratch.mkdir()
        self.scenes = [f'{i + 1:010x}' for i in range(49)] + [A.WARM_SCENE]
        self.axes = [(s, 5) for s in self.scenes]
        gt = self.root / 'synthetic_gt'
        identities = []
        for s in self.scenes:
            path = gt / 'val' / s / 'segment.npy'
            path.parent.mkdir(parents=True)
            # Only the first column is the native semantic axis.
            np.save(path, np.array([[0, 999], [17, 999], [99, 0], [-1, 1], [2, 999]], dtype=np.int16), allow_pickle=False)
            identities.append((s, C.sha(path.read_bytes()), 3))
        self.ds = replace(C.DATASETS['scpp'], root=gt, scene_count=50, points=250, valid_points=150,
                          axes_sha256=C.axes_sha(self.axes), gt_inventory_sha256=C.axes_sha(identities))
        self.gate = '8' * 64
        self.native = self.make_arm('native_sgca')
        self.stream = self.make_arm('folded_stream')

    def row(self, arm, scene):
        native = arm == 'native_sgca'
        wire = dict(native_fragment_256d_features=5120 if native else 0,
                    native_fragment_probabilities=600 if native else 0,
                    stream_representative_source=0 if native else 3,
                    stream_representative_mix=0 if native else 720,
                    stream_scalar_diagnostics=0 if native else 88)
        diag = None if native else dict(dict.fromkeys(A.STREAM_ZERO, 0), min_visits=1, max_visits=2, total_visits=5,
                                        accumulator_bytes=1092, policy='abort; no fallback is inferred from projected scores')
        return dict(scene=scene, arm=arm, raw_points=5, representatives=3, fragments=2, backbone_forwards=2,
                    fragment_visits=5, largest_fragment=3, scene_seed=A.scene_seed(C, scene),
                    inverse_sha256=C.sha(scene.encode('ascii')), reconstruction_applied_points=4,
                    native_fallback_representatives=0 if native else None, stream_diagnostics=diag, numeric=None,
                    query_feature_256d_d2h_bytes=wire['native_fragment_256d_features'], d2h_bytes=wire,
                    total_selected_d2h_bytes=sum(wire.values()))

    def arrays(self, arm):
        labels = {k: np.array([0, 12, 0, 0, 1], dtype=np.uint8) for k in A.STAGES}
        if arm == 'folded_stream':
            labels['a075'][0] = 1
        return labels

    def save_prediction(self, root, row, labels):
        name = row['scene'] + '.npz'
        path = root / 'predictions' / name
        np.savez_compressed(path, **labels)
        payload = path.read_bytes()
        row.update(prediction_file='predictions/' + name, prediction_bytes=len(payload), prediction_sha256=C.sha(payload),
                   labels_sha256={k: C.sha(labels[k].tobytes()) for k in A.STAGES})

    def write_run(self, root, doc):
        idx = ''.join(f'{r["scene"]}:{r["prediction_sha256"]}\n' for r in sorted(doc['rooms'], key=lambda r: r['scene']))
        doc['prediction_index_sha256'] = C.sha(idx.encode('ascii'))
        return root, write_json(root / A.RUN_FILE, doc)

    def make_arm(self, arm):
        root = self.root / arm
        (root / 'predictions').mkdir(parents=True)
        rooms = []
        for s in self.scenes:
            row = self.row(arm, s)
            self.save_prediction(root, row, self.arrays(arm))
            rooms.append(row)
        rt = dict(uuid=A.GPU_UUIDS[36], reservation_id=36, device='Synthetic A800 fixture',
                  torch='2.1.0+cu118', cuda='11.8', numpy='1.24.3', scipy='1.10.1', python='3.8.20',
                  cpu_threads=4, amp=False, tf32=False, isolated_network_namespace=True)
        doc = dict(A.seal_identity(C, arm), parent_stream_gate_sha256=self.gate, runtime=rt, rooms=rooms,
                   run_nonce='1' * 32 if arm == 'native_sgca' else '2' * 32, scene_order=self.scenes,
                   class_names=self.ds.class_names, raw_class_ids=self.ds.raw_ids, warmup=[self.row(arm, A.WARM_SCENE)],
                   geometry_open_counts={f'{s}/{k}.npy': 2 for s in self.scenes for k in A.GEOMETRY},
                   budget=dict(raw_points=self.ds.points,
                               query_feature_256d_d2h_bytes=sum(r['query_feature_256d_d2h_bytes'] for r in rooms),
                               selected_d2h_bytes=sum(r['total_selected_d2h_bytes'] for r in rooms)))
        return self.write_run(root, doc)

    def change_stream(self, alter):
        root, _ = self.stream
        doc = json.loads((root / A.RUN_FILE).read_bytes())
        alter(doc)
        return self.write_run(root, doc)

    def evaluate(self, stream=None, gate_sha=None):
        return A.evaluate(C, self.native, self.stream if stream is None else stream, self.out, self.scratch,
                          datasets={'scpp': self.ds}, gate_sha=self.gate if gate_sha is None else gate_sha)

    def no_gt(self, why, **kwargs):
        with patch.object(C, 'read_target', side_effect=AssertionError('GT access during invalid preflight')) as trap:
            with self.assertRaisesRegex(ValueError, why):
                self.evaluate(**kwargs)
            trap.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_offline_preflight_cli_opens_no_targets(self):
        stdout = io.StringIO()
        with patch.object(A, 'load_core', return_value=C), patch.object(C, 'DATASETS', {'scpp': self.ds}), \
                patch.object(C, 'read_target', side_effect=AssertionError('preflight-only GT')) as trap, redirect_stdout(stdout):
            code = A.main(['--native', str(self.native[0]), self.native[1], '--stream', str(self.stream[0]), self.stream[1],
                           '--gate-sha256', self.gate, '--preflight-only', '--scratch-dir', str(self.scratch)])
            trap.assert_not_called()
        self.assertEqual(code, 0)
        doc = json.loads(stdout.getvalue())
        self.assertEqual((doc['status'], doc['scenes'], doc['gt_files_opened']), ('verified', 50, 0))
        self.assertEqual(doc['branches'], list(A.STAGES))
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_cpu_scores_both_full_arms_after_snapshots_and_reuses_gt(self):
        events = []
        snapshot, read = C.snapshot_predictions, C.read_target

        def stage(run, target):
            snapshot(run, target)
            events.append(run.scope)

        def gt(ds, scene, n):
            events.append(scene)
            return read(ds, scene, n)

        with patch.object(C, 'snapshot_predictions', stage), patch.object(C, 'read_target', gt):
            result = self.evaluate()
        self.assertEqual(events, list(A.ARMS) + self.scenes)
        doc = json.loads((self.out / 'eval.json').read_bytes())
        n, s = doc['runs']
        self.assertEqual(doc['gt_files_opened'], 50)
        self.assertEqual(n['scores']['a075']['accuracy'], 100)
        self.assertAlmostEqual(s['scores']['a075']['accuracy'], 200 / 3)
        self.assertAlmostEqual(doc['folded_minus_native_pp']['a075']['accuracy'], -100 / 3)
        self.assertEqual(doc['datasets']['scpp']['valid_points'], 150)
        seal = (self.out / 'evaluation_seal.json').read_bytes()
        self.assertEqual(result['evaluation_seal_sha256'], C.sha(seal))
        self.assertEqual(json.loads(seal)['core_scorer_sha256'], A.CORE_SHA256)
        with np.load(self.out / 'confusion.npz', allow_pickle=False) as cm:
            self.assertEqual(cm['run_001'].shape, (3, 30, 30))
            self.assertEqual(cm['run_002'][2, 0, 1], 50)

    def test_50th_stream_file_digest_damage_is_zero_gt(self):
        path = self.stream[0] / 'predictions' / (self.scenes[-1] + '.npz')
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        self.no_gt('prediction file SHA-256 mismatch')

    def test_50th_stream_file_resealed_with_bad_dtype_shape_range_or_key(self):
        variants = (
            (lambda a: a.update(b0=a['b0'].astype(np.int8)), 'member shape, dtype'),
            (lambda a: a.update(b0=a['b0'][:, None]), 'member shape, dtype'),
            (lambda a: a['a075'].fill(30), 'out-of-range prediction'),
            (lambda a: a.update(extra=a['b0']), 'branch members'),
        )
        for transform, why in variants:
            with self.subTest(why=why):
                labels = self.arrays('folded_stream')
                transform(labels)
                run = self.change_stream(lambda d: self.save_prediction(self.stream[0], d['rooms'][-1], labels))
                self.no_gt(why, stream=run)

    def test_invalid_external_digest_member_sha_and_inventory(self):
        self.no_gt('CLI run seal SHA-256 mismatch', stream=(self.stream[0], '3' * 64))
        run = self.change_stream(lambda d: d['rooms'][-1]['labels_sha256'].update(a075='3' * 64))
        self.no_gt('wrong member SHA-256', stream=run)
        extra = self.stream[0] / 'predictions' / 'unsealed.npz'
        extra.write_bytes(b'test')
        self.no_gt('prediction directory inventory', stream=run)

    def test_invalid_phase_and_calibration_fail_before_snapshot(self):
        path = self.stream[0] / A.RUN_FILE
        pristine = path.read_bytes()
        for change in (lambda d: d.update(phase='bench'), lambda d: d['calibration'].update(beta=0.5)):
            with self.subTest(change=change):
                path.write_bytes(pristine)
                self.no_gt('not the frozen full independent arm', stream=self.change_stream(change))

    def test_different_gpu_gate_inverse_or_scene_order_fails(self):
        path = self.stream[0] / A.RUN_FILE
        pristine = path.read_bytes()

        def inverse(doc):
            doc['rooms'][-1]['inverse_sha256'] = doc['warmup'][0]['inverse_sha256'] = '4' * 64

        def scene_order(doc):
            doc['rooms'].reverse()
            doc['scene_order'].reverse()

        for change, reason in (
            (lambda d: d['runtime'].update(uuid=A.GPU_UUIDS[35], reservation_id=35), 'same physical GPU'),
            (lambda d: d.update(parent_stream_gate_sha256='4' * 64), 'parent stream gate SHA'),
            (inverse, 'independent inverse axis'),
            (scene_order, 'ordered raw scene axes'),
        ):
            with self.subTest(reason=reason):
                path.write_bytes(pristine)
                self.no_gt(reason, stream=self.change_stream(change))
        path.write_bytes(pristine)
        self.no_gt('parent stream gate SHA', gate_sha='a' * 64)

    def test_stream_requires_resolved_diagnostics_and_no_feature_d2h(self):
        path = self.stream[0] / A.RUN_FILE
        pristine = path.read_bytes()
        run = self.change_stream(lambda d: d['rooms'][-1]['stream_diagnostics'].update(exact_zero_score_rows=1))
        self.no_gt('diagnostics are not a resolved', stream=run)
        path.write_bytes(pristine)
        run = self.change_stream(lambda d: d['rooms'][-1].update(query_feature_256d_d2h_bytes=4))
        self.no_gt('arm D2H ledger differs', stream=run)

    def test_wrong_core_bytes_not_executed(self):
        path = self.root / A.CORE_NAME
        path.write_text("raise AssertionError('unverified source executed')", encoding='ascii')
        with self.assertRaisesRegex(ValueError, 'Locked scorer SHA-256 mismatch'):
            A.load_core(path)


if __name__ == '__main__':
    unittest.main(verbosity=2)
