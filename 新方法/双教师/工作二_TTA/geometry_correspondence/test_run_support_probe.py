#!/usr/bin/env python3
"""N9 synthetic CPU-only worker fixtures. Never reads real bank/context data."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

SPEC = importlib.util.spec_from_file_location('n9_support_tested', Path(__file__).with_name('run_support_probe.py'))
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)
RSPEC = importlib.util.spec_from_file_location('n9_rigid_tested', Path(__file__).with_name('rigid.py'))
RIGID = importlib.util.module_from_spec(RSPEC)
RSPEC.loader.exec_module(RIGID)


def geometry():
    xyz = np.array([[0.,0.,0.],[.18,0.,.03],[-.14,.08,-.04],
                    [.02,-.18,.02],[.04,.03,.20],[-.05,-.06,-.18]],np.float32)
    normal = np.random.default_rng(22).normal(size=xyz.shape)
    return xyz, normal


def fixture(root):
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    labels = np.tile(np.arange(57,dtype=np.int64),2)
    n = len(labels)
    scene = np.array(['scene0000_00']*57+['scene0001_00']*57)
    center = np.zeros((n,3),np.float32)
    pointid = np.arange(n,dtype=np.int64)
    bank = root/'bank.npz'
    np.savez(bank,label=labels,scene=scene,point_id=pointid,coord=center,feat=np.ones((n,256),np.float32),patch=np.zeros(n))
    p0 = np.full((n,57),1/57,np.float32)
    ids = np.array([np.arange(57,65) if i<57 else np.arange(8) for i in range(n)],np.int64)
    cand = dict(query_row=np.arange(n,dtype=np.int64),candidate_row=ids,sim=np.zeros((n,8),np.float64),
                source_p0=p0,source_feat=np.ones((n,256),np.float32),scene=scene,point_id=pointid,coord=center)
    xyz, normals = geometry()
    coord, normal = np.zeros((n,33,3),np.float32),np.zeros((n,33,3),np.float64)
    coord[:,:6],normal[:,:6] = xyz,normals
    context_ids = np.full((n,33),-1,np.int64)
    context_ids[:,0] = pointid
    for i in range(n):
        context_ids[i,1:6] = np.arange(1000,1005)
    context = dict(coord=coord,normal=normal,point_id=context_ids,valid_count=np.full(n,6,np.int32),
                   bank_row=np.arange(n,dtype=np.int64),scene=scene.copy(),center_point_id=pointid.copy(),
                   status=np.zeros(n,np.int8),eligible=np.ones(n,bool),candidate_count=np.full(n,6,np.int64))
    manifest = dict(allowed_labels_by_scene={str(s):list(range(57)) for s in np.unique(scene)})
    return SimpleNamespace(bank=str(bank)),cand,context,M.rooms_of(scene),manifest,labels


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.args,self.cand,self.ctx,self.rooms,self.meta,self.y = fixture(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_python38_cpu_and_line_limit(self):
        source = Path(M.__file__).read_text(encoding='utf-8')
        ast.parse(source,feature_version=(3,8))
        self.assertLessEqual(len(source.splitlines()),350)
        self.assertEqual(M.BUDGET,300)
        self.assertEqual(M.os.environ['CUDA_VISIBLE_DEVICES'],'')
        self.assertEqual(M.os.environ['OPENBLAS_NUM_THREADS'],'4')

    def test_label_reader_only_returns_training_rows(self):
        for room in np.unique(self.rooms):
            mask = self.rooms != room
            np.testing.assert_array_equal(M.labels_at(self.args.bank,mask),self.y[mask])
        mask = np.arange(len(self.y))%3==0
        np.testing.assert_array_equal(M.labels_at(self.args.bank,mask),self.y[mask])
        np.testing.assert_array_equal(M.labels_at(self.args.bank,np.zeros(len(self.y),bool)),np.empty(0,np.int64))

    def test_room_denominator_uses_all_authorized_rooms_and_max(self):
        labels = np.r_[np.arange(57),0,0]
        rooms = np.concatenate((np.full(57,'r1'), ['r2','r2']))
        ids = np.array([[0,57,58,1,2,3,4,5]])
        sim = np.array([[.8,.6,.2,0,0,0,0,0]])
        eligible = np.ones((1,8),bool); passed = eligible.copy()
        result = M.room_scores(labels,rooms,ids,sim,eligible,passed)
        self.assertAlmostEqual(result[0,0,0],(.9+.8)/2)
        eligible[0,1:3]=False
        result = M.room_scores(labels,rooms,ids,sim,eligible,passed)
        self.assertAlmostEqual(result[1,0,0],.9/2)  # missing room stays in denominator
        labels = np.r_[np.arange(57),0,0,0]
        rooms = np.concatenate((np.full(57,'r1'), ['r2','r2','r3']))
        result = M.room_scores(labels,rooms,ids,sim,np.ones((1,8),bool),passed)
        self.assertAlmostEqual(result[0,0,0],(.9+.8)/3)

    def test_missing_class_after_whole_room_exclusion_fails(self):
        with self.assertRaises(ValueError):
            M.room_scores(np.arange(56),np.full(56,'r'),np.arange(8)[None,:],
                          np.zeros((1,8)),np.ones((1,8),bool),np.ones((1,8),bool))

    def test_zero_evidence_preserves_float32_source_bytes(self):
        p = self.cand['source_p0'][:2].copy()
        p[0,0] += np.float32(1e-7)  # do not silently re-normalize no-evidence rows
        fused = M.fuse(p,np.zeros((3,2,57)))
        for branch in fused:
            self.assertEqual(branch.tobytes(),p.tobytes())
        evidence = np.zeros((3,2,57)); evidence[2,0,0]=1
        fused = M.fuse(p,evidence)
        self.assertEqual(fused[3,1].tobytes(),p[1].tobytes())
        expected = p[0].astype(np.float64)*(1+evidence[2,0]); expected /= expected.sum()
        np.testing.assert_array_equal(fused[3,0],expected.astype(np.float32))

    def test_context_actual_int_status_and_padding(self):
        M.context_contract(self.ctx,self.cand)
        for mutation in ('status','eligible','count','padding','center'):
            changed = {key:value.copy() for key,value in self.ctx.items()}
            if mutation=='status': changed['status']=np.full(len(self.y),'ok')
            if mutation=='eligible': changed['eligible'][0]=False
            if mutation=='count': changed['valid_count'][0]=34
            if mutation=='padding': changed['point_id'][0,6]=42
            if mutation=='center': changed['coord'][0,0,0]=.01
            with self.assertRaises(ValueError,msg=mutation): M.context_contract(changed,self.cand)

    def test_inference_caches_descriptors_and_uses_true_int8_ok(self):
        desc_calls, pair_calls, masks = [],[],[]
        class Helper:
            def describe_patch(_,coord,normal):
                desc_calls.append(len(coord)); return RIGID.describe_patch(coord,normal)
            def validate_pair(_,q,qn,s,sn,**kwargs):
                pair_calls.append((len(q),len(s)))
                self.assertEqual(set(kwargs),{'qdescriptor','sdescriptor'})
                return RIGID.validate_pair(q,qn,s,sn,**kwargs)
        reader = M.labels_at
        def checked_reader(path,mask):
            masks.append(mask.copy())
            self.assertEqual(len(np.unique(self.rooms[mask])),1)
            return reader(path,mask)
        with mock.patch.object(M,'labels_at',side_effect=checked_reader):
            prob,flags,reasons=M.infer(self.args,self.cand,self.ctx,self.rooms,self.meta,Helper(),lambda:None,lambda *a:None)
        self.assertEqual(len(desc_calls),len(self.y))
        self.assertEqual(len(pair_calls),len(self.y)*8)
        self.assertEqual(len(masks),2)
        self.assertTrue(flags['eligible'].all())
        self.assertTrue(flags['main_pass'].all())
        self.assertEqual(reasons['passed'],len(self.y)*8)
        self.assertTrue(np.isfinite(flags['validation_max_residual']).all())
        np.testing.assert_array_equal(prob[1],prob[2]); np.testing.assert_array_equal(prob[2],prob[3])

    def test_invalid_context_abstains_without_matching_or_padding(self):
        self.ctx['status'][:]=1; self.ctx['eligible'][:]=False
        helper=SimpleNamespace(describe_patch=mock.Mock(),validate_pair=mock.Mock())
        prob,flags,reasons=M.infer(self.args,self.cand,self.ctx,self.rooms,self.meta,helper,lambda:None,lambda *a:None)
        helper.describe_patch.assert_not_called(); helper.validate_pair.assert_not_called()
        self.assertFalse(flags['eligible'].any()); self.assertFalse(flags['main_pass'].any())
        self.assertTrue(np.isnan(flags['validation_max_residual']).all())
        self.assertEqual(reasons['invalid_context'],len(self.y)*8)
        np.testing.assert_array_equal(prob[2],self.cand['source_p0'])
        np.testing.assert_array_equal(prob[3],self.cand['source_p0'])
        result=M.evaluate(self.y,self.rooms,prob.argmax(2),flags['main_pass'])
        self.assertEqual(result['decision'],'stop')
        self.assertFalse(result['performance_gates']['cross_room_pass'])

    def test_query_room_labels_do_not_change_held_predictions(self):
        output=M.infer(self.args,self.cand,self.ctx,self.rooms,self.meta,RIGID,lambda:None,lambda *a:None)[0]
        changed=self.y.copy(); changed[:57]=np.roll(changed[:57],1)
        with np.load(self.args.bank,allow_pickle=False) as archive:
            values={key:archive[key] for key in archive.files}
        values['label']=changed; np.savez(self.args.bank,**values)
        revised=M.infer(self.args,self.cand,self.ctx,self.rooms,self.meta,RIGID,lambda:None,lambda *a:None)[0]
        np.testing.assert_array_equal(output[:,:57],revised[:,:57])

    def test_class_room_metrics_and_tie_control_stop(self):
        # Class 0 has 100 points in one room and one point in another: room mean is 50%.
        y=np.r_[np.zeros(101,np.int64),np.arange(1,57)]
        rooms=np.concatenate((np.full(100,'a'),['b'],np.full(56,'a')))
        pred=np.tile(y,(4,1)); pred[:,100]=1
        result=M.evaluate(y,rooms,pred,np.zeros((len(y),8),bool))
        self.assertAlmostEqual(result['results']['source']['class_accuracy'][0],.5)
        self.assertEqual(result['best_control'],'descriptor_all')
        self.assertEqual(result['decision'],'stop')

    def test_failure_attempts_all_three_terminal_files_after_one_write_error(self):
        out=Path(self.tmp.name)/'failed_attempt'
        argv=[]
        for key,value in {'bank':'unused','bank-manifest':'unused','candidate-dir':'unused',
                          'context-dir':'unused','rigid-path':'unused','out-dir':str(out),
                          'candidate-seal-sha256':'a'*64,'context-seal-sha256':'b'*64}.items():
            argv += ['--'+key,value]
        calls=[]; writer=M.write
        def broken(path,value):
            calls.append(Path(path).name)
            if Path(path).name=='run.json': raise OSError('synthetic run write failure')
            writer(path,value)
        with mock.patch.object(M,'load_inputs',side_effect=ValueError('synthetic input failure')), \
             mock.patch.object(M,'write',side_effect=broken):
            with self.assertRaisesRegex(ValueError,'synthetic input failure'): M.main(argv)
        self.assertEqual(calls,['run.json','progress.json','summary.json'])
        self.assertFalse(M.read(out/'summary.json')['completed'])
        self.assertEqual(M.read(out/'progress.json')['decision'],'incomplete')

    def test_seal_exact_files_SHA_and_traversal(self):
        root=Path(self.tmp.name)/'sealed'; root.mkdir()
        (root/'data').write_bytes(b'a')
        seal=dict(status='sealed',labels_read=False,files={'data':M.sha(root/'data')})
        M.write(root/'seal.json',seal)
        M.sealed(root,'seal.json',M.sha(root/'seal.json'),{'data'})
        with self.assertRaises(ValueError): M.sealed(root,'seal.json',M.sha(root/'seal.json'),{'data','missing'})
        (root/'data').write_bytes(b'b')
        with self.assertRaises(ValueError): M.sealed(root,'seal.json',M.sha(root/'seal.json'),{'data'})
        seal['files']={'../evil':'a'*64}; M.write(root/'seal.json',seal)
        with self.assertRaises(ValueError): M.sealed(root,'seal.json',M.sha(root/'seal.json'),{'../evil'})


if __name__=='__main__':
    unittest.main()
