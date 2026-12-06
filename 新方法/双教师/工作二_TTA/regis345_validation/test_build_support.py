#!/usr/bin/env python3
"""CPU synthetic tests for registration-three-to-five support construction."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


ROOT = Path(__file__).resolve().parent.parent
REMOTE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
if (ROOT/'joint_inference'/'build_memory.py').is_file():
    paths = dict(worker=ROOT/'regis345_validation'/'build_support.py',
                 builder=ROOT/'joint_inference'/'build_memory.py', extractor=ROOT/'joint_inference'/'feature_io.py',
                 cache=ROOT/'frozen_cache'/'run.py')
else:
    paths = dict(worker=Path(__file__).resolve().with_name('build_support.py'),
                 builder=REMOTE/'work2_joint_20261106'/'code'/'build_memory.py',
                 extractor=REMOTE/'work2_joint_20261106'/'code'/'feature_io.py',
                 cache=REMOTE/'work2_frozen_cache_20261108'/'code_v1'/'run.py')
M = module(paths['worker'], '_regis2_support_test')
BUILDER, IO = M.load_original_builder(paths['builder'], paths['extractor'])
REF = module(paths['cache'], '_regis2_cache_test')
torch.set_num_threads(4)


def make_extracted(scene='scene0001_00', count=8):
    ids = np.arange(count, dtype=np.int64)
    coord = np.zeros((count, 3), np.float32); coord[:, 0] = ids.astype(np.float32)*.03
    feat = np.zeros((count, 256), np.float32); feat[:, 0] = 1.; feat[:, 1] = ids
    prob = np.full((count, 57), 1./57, np.float32)
    return dict(point_id=ids, coord=coord, feat=feat, prob=prob,
        checks=dict(query_gt_loaded=False, same_forward=True, amp=False, point_id_is_raw_row=True,
                    raw_points=count, scene_seed=IO.stable_seed(M.SEED, 'train', scene)),
        timings=dict(fragments=1, total_s=0.))


class FakeTerminal:
    def __init__(self):
        self.forward_completed = self.forward_attempted = 0
        self.forward_executed = False; self.secondary = []; self.cost = {}
    def check(self): pass
    def progress(self, *args, **kwargs): pass


class DummyModel(torch.nn.Module):
    def forward(self, x): return x+1


class FakeExtractor:
    def __init__(self, extracted, model_sha='synthetic'):
        self.extracted = extracted; self.model = DummyModel(); self.calls = 0; self.model_sha = model_sha
    def sha256_model(self): return self.model_sha
    def extract_scene(self, scene, split='train'):
        self.calls += 1; self.model(torch.zeros(1)); return self.extracted


class Tests(unittest.TestCase):
    def test_01_real_builder_same_pass_original_sampling(self):
        scene = 'scene0001_00'; sample = make_extracted(scene); labels = np.zeros(8, np.int32)
        extractor, terminal = FakeExtractor(sample), FakeTerminal()
        block, prob, record = M.scene_occurrences(extractor, BUILDER, scene, {0: 2}, labels, terminal, 'synthetic')
        self.assertEqual(extractor.calls, 1); self.assertEqual(terminal.forward_completed, 1)
        self.assertTrue(terminal.forward_executed); self.assertEqual(record['forward_fragments'], 1)
        np.testing.assert_array_equal(prob, sample['prob'][block['point_id']])
        np.testing.assert_array_equal(block['feat'], sample['feat'][block['point_id']])
        np.testing.assert_array_equal(block['label'], labels[block['point_id']])
        self.assertEqual(len(extractor.model._forward_hooks), 0)

    def test_02_occurrence_dedup_is_stable_and_conflict_fails(self):
        sample = make_extracted(); labels = np.zeros(8, np.int32)
        bank, _ = BUILDER._scene_memory('scene0001_00', sample, labels, {0: 2}, M.SEED)
        probs = sample['prob'][bank['point_id']].copy()
        overlapping = {key: value[:1].copy() for key, value in bank.items()}
        overlapping['patch'] = np.asarray(['00:scene0001_00:99'])
        bank = {key: np.concatenate((value, overlapping[key])) for key, value in bank.items()}
        probs = np.concatenate((probs, probs[:1]))
        originals, control, source, names = M.assemble([bank], [probs])
        self.assertGreater(len(originals['label']), len(control['label']))
        self.assertEqual(source['row_index'].tolist(), list(range(len(source['row_index']))))
        self.assertEqual(source['feat'].tobytes(), control['feat'].tobytes())
        self.assertEqual(source['coord'].tobytes(), control['coord'].tobytes())
        self.assertEqual(source['prob'].tobytes(), sample['prob'][control['point_id']].tobytes())
        self.assertTrue(names); self.assertEqual(control['patch'].dtype, np.int32)
        changed = probs.copy(); seen = {}; repeated = None
        for i, pid in enumerate(bank['point_id']):
            if int(pid) in seen:
                repeated = i; break
            seen[int(pid)] = i
        self.assertIsNotNone(repeated); changed[repeated, 0] += np.float32(.001)
        with self.assertRaisesRegex(ValueError, 'duplicate support point data conflict'):
            M.assemble([bank], [changed])

    def test_03_room_gate_and_source_identity(self):
        n = 4; feats = np.zeros((n,256), np.float32); feats[:,0] = 1.
        control = dict(scene=np.array(['scene0001_00','scene0002_00','scene0001_00','scene0002_00']),
                       point_id=np.arange(n,dtype=np.int64), coord=np.zeros((n,3),np.float32), feat=feats,
                       label=np.array([0,0,1,1],np.int32), patch=np.arange(n,dtype=np.int32))
        source = dict(row_index=np.arange(n,dtype=np.int64),scene=control['scene'].copy(),
                      point_id=control['point_id'].copy(),coord=control['coord'].copy(),feat=feats.copy(),
                      prob=np.full((n,2),.5,np.float32))
        result = M.validate_outputs(control, source, 2, True)
        self.assertTrue(result['full_class_room_check_passed'])
        self.assertEqual(result['physical_room_counts_by_class'], {'0':2,'1':2})
        control['scene'][1] = 'scene0001_01'; source['scene'][1] = 'scene0001_01'
        with self.assertRaisesRegex(ValueError, 'two physical rooms'):
            M.validate_outputs(control, source, 2, True)
        smoke = M.validate_outputs(control, source, 2, False)
        self.assertIsNone(smoke['full_class_room_check_passed'])
        source['point_id'][0] = 99
        with self.assertRaisesRegex(ValueError, 'bank/source byte mismatch'):
            M.validate_outputs(control, source, 2, False)

    def test_04_authorized_mask_audit_and_registration(self):
        class Labels:
            def load_authorized_support_labels(self, scene, novel, allow_base=True):
                self.received = (scene, novel, allow_base)
                return np.array([0,12,12,-1], np.int32)
        source = Labels(); labels, audit = M.masked_support(source, 'scene0001_00', {0:2, 12:2})
        self.assertEqual(source.received, ('scene0001_00', [12], True))
        self.assertEqual(audit['authorized_class_point_counts'], {'0':1,'12':2})
        self.assertEqual(audit['masked_labels_sha256'], hashlib.sha256(labels.astype('<i4').tobytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, 'no points'):
            M.masked_support(source, 'scene0001_00', {0:1,13:1})
        names = ['scene%04d_00' % i for i in range(312)]
        plan = dict(schema_version=1, split='val', official_scene_count=312, labels_read=False,
                    scenes=[{'scene': name} for name in names])
        class Scenes:
            def list_scenes(self, split):
                return names if split == 'val' else ['scene9999_00']
        train_rooms, val_rooms = M.validate_split_isolation(Scenes(), plan)
        self.assertFalse(train_rooms & val_rooms)
        class Overlap(Scenes):
            def list_scenes(self, split):
                return names if split == 'val' else ['scene0001_01']
        with self.assertRaisesRegex(ValueError, 'physical rooms overlap'):
            M.validate_split_isolation(Overlap(), plan)
        digest = 'a'*64
        def entry(regis):
            return dict(regis=regis, shot=5, registration_seed=regis*10, model_state_tensor_count=494,
                        config_path=str(Path('/tmp')/('cfg'+str(regis))),
                        checkpoint_path=str(Path('/tmp')/('checkpoint'+str(regis))),
                        registration_path=str(Path('/tmp')/('registration'+str(regis))),
                        original_config_path=str(Path('/tmp')/('original'+str(regis))),
                        config_sha256=digest, checkpoint_sha256=digest,
                        registration_sha256=digest, model_state_sha256=digest)
        ledger = dict(schema_version=1, dataset='ScanNet200', source_root=M.SOURCE_ROOT,
                      data_root=M.DATA_ROOT, protocol_sha256=digest,
                      registrations={'3':entry(3), '5':entry(5)})
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp)/'source_ledger.json'
            M.write_json(ledger_path, ledger)
            ledger_sha = M.sha(ledger_path)
            self.assertEqual(M.load_source_ledger(ledger_path, ledger_sha), ledger)
            with self.assertRaisesRegex(ValueError, 'ledger SHA mismatch'):
                M.load_source_ledger(ledger_path, 'b'*64)
        for regis in (3, 5):
            expected = ledger['registrations'][str(regis)]
            selected = M.validate_ledger(ledger, regis, expected['config_path'], expected['checkpoint_path'],
                                         expected['registration_path'], digest)
            self.assertEqual(selected['regis'], regis)
            other = ledger['registrations'][str(8-regis)]
            with self.assertRaisesRegex(ValueError, 'path mismatch'):
                M.validate_ledger(ledger, regis, other['config_path'], expected['checkpoint_path'],
                                  expected['registration_path'], digest)
        broken = dict(ledger, protocol_sha256='b'*64)
        with self.assertRaisesRegex(ValueError, 'protocol mismatch'):
            e = ledger['registrations']['3']
            M.validate_ledger(broken, 3, e['config_path'], e['checkpoint_path'], e['registration_path'], digest)

    def test_05_failure_evidence_budget_and_fresh_directory(self):
        sample = make_extracted(); labels = np.zeros(8,np.int32); terminal = FakeTerminal()
        class Fail(FakeExtractor):
            def extract_scene(self, scene, split='train'):
                self.model(torch.zeros(1)); raise RuntimeError('synthetic failure')
        extractor = Fail(sample)
        with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
            M.scene_occurrences(extractor, BUILDER, 'scene0001_00', {0:1}, labels, terminal, 'synthetic')
        self.assertEqual(terminal.forward_completed, 1)
        self.assertEqual(len(extractor.model._forward_hooks), 0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'attempt'; out.mkdir()
            terminal = M.Terminal(out,'smoke',3,started=M.time.monotonic()-301)
            with self.assertRaises(TimeoutError): terminal.check()
            args = ['--stage','smoke','--regis','3']
            for action in M.parser()._actions:
                if action.required and action.dest not in ('stage','regis','out_dir'):
                    args.extend([action.option_strings[0],'unused'])
            args.extend(['--out-dir',str(out)])
            with self.assertRaisesRegex(ValueError, 'fresh output'): M.main(args)
        self.assertEqual(M.BUDGETS, {'smoke':(300,330),'full':(7200,7230)})


if __name__ == '__main__':
    unittest.main()
