#!/usr/bin/env python3
"""Seven bounded CPU synthetic N20-B tests; no real bank, poses or dataset."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('n20b_under_test', Path(__file__).with_name('coverage.py'))
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)
RENDERER = ROOT/'render_semantics/render_preflight.py'


def fixture(root):
    scenes = ['scene0001_00','scene0002_00']; labels = np.tile(np.arange(57,dtype=np.int64),2)
    scene = np.repeat(np.asarray(scenes),57); ids = np.tile(np.arange(57,dtype=np.int64),2)
    coord = np.tile(np.asarray([[0.,0.,1.]],np.float32),(114,1))
    bank = root/'bank.npz'; manifest = root/'manifest.json'; protocol = root/'protocol.txt'
    np.savez_compressed(bank,scene=scene,point_id=ids,coord=coord,label=labels,
        feat=np.asarray([{'forbidden':True}],dtype=object),patch=np.asarray([{'forbidden':True}],dtype=object))
    meta = dict(control_memory_sha256=M.sha(bank),control_nodes=114,num_classes=57,num_base=12,
        physical_scene_by_scene={s:s[:9] for s in scenes},allowed_labels_by_scene={s:list(range(57)) for s in scenes},
        class_names=['c%d'%c for c in range(57)],classes=[dict(class_id=c,name='c%d'%c,raw_class_id=c+100,is_base=c<12) for c in range(57)])
    manifest.write_text(json.dumps(meta),encoding='utf-8'); protocol.write_text('synthetic fixed rules',encoding='utf-8')
    data,poses = root/'data',root/'poses'
    for s in scenes:
        (data/'train'/s).mkdir(parents=True); np.save(data/'train'/s/'coord.npy',coord[:57])
        (poses/s/'pose').mkdir(parents=True); np.savetxt(poses/s/'pose/00000.txt',np.eye(4))
    args = SimpleNamespace(renderer=str(RENDERER),renderer_sha256=M.RENDERER_SHA,bank=str(bank),bank_sha256=M.sha(bank),
        bank_manifest=str(manifest),bank_manifest_sha256=M.sha(manifest),protocol=str(protocol),protocol_sha256=M.sha(protocol),
        worker_sha256=M.sha(M.__file__),data_root=str(data),pose_root=str(poses),out_dir=str(root/'out'))
    return args,meta,dict(scene=scene,point_id=ids,coord=coord,room=np.repeat(np.asarray(['scene0001','scene0002']),57)),labels


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.args,self.meta,self.identity,self.labels=fixture(self.root); self.out=Path(self.args.out_dir); self.out.mkdir(); self.terminal=M.Terminal(self.out)
        self.patch=mock.patch.multiple(M,ROWS=114,SCANS=2,ROOMS=2,BANK_SHA=self.args.bank_sha256,MANIFEST_SHA=self.args.bank_manifest_sha256)
        self.patch.start(); self.renderer=M.renderer_module(RENDERER,M.RENDERER_SHA)
    def tearDown(self): self.patch.stop(); self.tmp.cleanup()

    def test_01_all_poses_checked_before_first_coord_and_bad_camera_fails(self):
        for camera in (np.zeros((4,4)),np.diag([2.,1.,1.,1.]),np.diag([-1.,1.,1.,1.])):
            with self.assertRaises(ValueError): self.renderer.validate_camera(camera)
        path=Path(self.args.pose_root)/'scene0002_00/pose/00000.txt'; np.savetxt(path,np.zeros((4,4)))
        actual_load=np.load; opened=[]
        def checked(path,*args,**kwargs):
            opened.append(str(path)); self.assertNotIn('coord.npy',str(path)); return actual_load(path,*args,**kwargs)
        with mock.patch.object(M.np,'load',side_effect=checked),mock.patch.object(M,'labels_at',side_effect=AssertionError('invalid pose read labels')):
            with self.assertRaisesRegex(ValueError,'camera'): M.execute(self.args,self.terminal)
        self.assertEqual(len(opened),1); self.assertTrue((self.out/'poses.jsonl').exists()); self.assertFalse((self.out/'scene_statistics.jsonl').exists())

    def test_02_authorized_ids_in_range_and_coord_byte_identity(self):
        coord=np.asarray([[0.,0.,1.],[1.,0.,1.]],np.float32)
        M.scene_geometry(self.renderer,coord,coord[[1]],np.asarray([1],np.int64))
        with self.assertRaisesRegex(ValueError,'outside'): M.scene_geometry(self.renderer,coord,coord[[1]],np.asarray([2],np.int64))
        bad=coord[[1]].copy(); bad[0,0]=np.nextafter(bad[0,0],np.float32(np.inf))
        with self.assertRaisesRegex(ValueError,'mismatch'): M.scene_geometry(self.renderer,coord,bad,np.asarray([1],np.int64))
        with self.assertRaisesRegex(ValueError,'float32'): M.scene_geometry(self.renderer,coord.astype(np.float64),coord[[1]],np.asarray([1],np.int64))

    def test_03_two_zbuffers_exact_depth_and_smallest_id_tie(self):
        coord=np.asarray([[0.,0.,1.],[0.,0.,1.],[0.,0.,2.]],np.float32)
        local,stats=M.render_support(self.renderer,coord,np.eye(4),np.arange(3,dtype=np.int64))
        np.testing.assert_array_equal(local['visible_mask'],[True,False,False]); self.assertEqual(stats['valid_pixels'],9)
        self.assertTrue(stats['two_zbuffers_exact']); original=self.renderer.reference_zbuffer
        def changed(*args):
            owner,depth=original(*args); depth[depth<np.inf]+=1.; return owner,depth
        with mock.patch.object(self.renderer,'reference_zbuffer',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'two-zbuffer'): M.render_support(self.renderer,coord,np.eye(4),np.arange(3,dtype=np.int64))

    def test_04_visible_support_patch_csr_dedup_and_zero_visibility(self):
        # A 3x3 splat centered on (14,14) crosses exactly four patch cells.
        coord=np.asarray([[(14.-319.5)/320.,(14.-239.5)/320.,1.],[0.,0.,-1.]],np.float32)
        local,stats=M.render_support(self.renderer,coord,np.eye(4),np.arange(2,dtype=np.int64))
        np.testing.assert_array_equal(local['visible_mask'],[True,False]); np.testing.assert_array_equal(local['patch_offsets'],[0,4,4])
        np.testing.assert_array_equal(local['patch_index'],[0,1,46,47]); self.assertEqual(stats['visible_support_points'],1)
        local,stats=M.render_support(self.renderer,coord[[1]],np.eye(4),np.asarray([0],np.int64))
        np.testing.assert_array_equal(local['patch_offsets'],[0,0]); self.assertEqual(len(local['patch_index']),0); self.assertEqual(stats['valid_pixels'],0)

    def test_05_canonical_authorization_and_two_room_deletion_gate(self):
        result=M.inventory(self.labels,self.identity,np.ones(114,bool),self.meta)
        self.assertTrue(result['coverage_eligible']); self.assertEqual(result['decision'],'coverage_pass')
        mask=np.ones(114,bool); mask[57]=False; result=M.inventory(self.labels,self.identity,mask,self.meta)
        self.assertFalse(result['coverage_eligible']); self.assertEqual(result['decision'],'stop'); self.assertIn(0,result['insufficient_classes'])
        bad=copy.deepcopy(self.meta); bad['allowed_labels_by_scene']['scene0001_00']=[]
        with self.assertRaisesRegex(ValueError,'unauthorized'): M.inventory(self.labels,self.identity,mask,bad)
        bad=copy.deepcopy(self.meta); bad['classes'][0]['class_id']=1
        with self.assertRaisesRegex(ValueError,'canonical'): M.bank_identity(self.args.bank,bad)

    def test_06_geometry_seal_before_only_support_label_inventory_stop_is_completed(self):
        calls,members=[],[]; reader=M.labels_at; actual_get=np.lib.npyio.NpzFile.__getitem__; actual_load=np.load
        def checked_labels(path):
            seal=M.verify_seal(self.out,'geometry_seal.json'); self.assertFalse(seal['labels_read']); self.assertEqual(seal['scans_completed'],2)
            self.assertEqual(len((self.out/'scene_statistics.jsonl').read_text().splitlines()),2); calls.append(str(path)); return reader(path)
        def checked_get(archive,key):
            if Path(archive.zip.filename).resolve()==Path(self.args.bank).resolve(): members.append(key); self.assertIn(key,('scene','point_id','coord'))
            return actual_get(archive,key)
        def checked_load(path,*args,**kwargs):
            self.assertNotIn('color',str(path)); self.assertNotIn('segment',str(path)); return actual_load(path,*args,**kwargs)
        with mock.patch.object(M,'labels_at',side_effect=checked_labels),mock.patch.object(np.lib.npyio.NpzFile,'__getitem__',checked_get),mock.patch.object(M.np,'load',side_effect=checked_load):
            result=M.execute(self.args,self.terminal)
        self.assertEqual(len(calls),1); self.assertEqual(set(members),{'scene','point_id','coord'})
        self.assertEqual(result['decision'],'stop'); self.assertFalse(result['coverage_eligible']); self.assertTrue(self.terminal.finish(result))
        record=json.loads((self.out/'summary.json').read_text()); self.assertTrue(record['completed']); self.assertEqual(record['status'],'completed')
        self.assertFalse(record['method_success']); self.assertFalse(record['semantic_evaluation']); self.assertEqual(record['index'],2)
        with np.load(self.out/'coverage.npz',allow_pickle=False) as data:
            self.assertEqual(data['visible_mask'].shape,(114,)); self.assertEqual(int(data['visible_mask'].sum()),2)
            self.assertEqual(data['patch_offsets'].shape,(115,)); self.assertNotIn('owner',data.files)
        M.verify_seal(self.out,'snapshot_seal.json')
        with self.assertRaises(FileExistsError): M.write(self.out/'coverage.npz',{},arrays=True)
        (self.out/'coverage.npz').write_bytes(b'tamper')
        with self.assertRaisesRegex(ValueError,'changed'): M.verify_seal(self.out,'geometry_seal.json')

    def test_07_failure_preserves_completed_scene_and_never_reads_labels(self):
        path=Path(self.args.data_root)/'train/scene0002_00/coord.npy'; coord=np.load(path); coord[0,0]=1.; np.save(path,coord)
        error=None
        with mock.patch.object(M,'labels_at',side_effect=AssertionError('partial geometry read labels')):
            try: M.execute(self.args,self.terminal)
            except ValueError as problem: error=problem
        self.assertIsNotNone(error); self.assertTrue((self.out/'scene_scene0001_00.npz').exists()); self.assertTrue((self.out/'poses.npz').exists())
        self.assertFalse((self.out/'geometry_seal.json').exists()); self.assertFalse(self.terminal.finish({},error))
        record=json.loads((self.out/'run.json').read_text()); self.assertFalse(record['completed']); self.assertEqual(record['status'],'failed')
        self.assertIn('coordinate mismatch',record['primary_error']['traceback'])
        terminal=M.Terminal(self.root); calls=[]; terminal.expire(lambda:calls.append(True)); self.assertEqual(calls,[True])
        with self.assertRaises(TimeoutError): terminal.check()


if __name__=='__main__': unittest.main()
