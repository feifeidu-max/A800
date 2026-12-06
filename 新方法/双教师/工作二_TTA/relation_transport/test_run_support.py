#!/usr/bin/env python3
"""Eight synthetic CPU fixtures; no real bank, CUDA, source model or effects."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
import torch

SPEC=importlib.util.spec_from_file_location('n13_support_under_test',Path(__file__).with_name('run_support.py'))
M=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)

class MockOps:
    def __init__(self): self.calls=[]
    def solve_pair_batch(self,q,qn,s,sn,qmask,smask,relation_permutation):
        self.calls.append((len(q),relation_permutation.cpu().numpy().copy()))
        count=len(q); mass=torch.full((count,33),1/33,dtype=torch.float64)
        T=mass[:,:,None]*mass[:,None,:]/(32/33); T[:,0,:]=0; T[:,:,0]=0; T[:,0,0]=1/33
        flags={k:torch.ones(count,dtype=torch.bool) for k in ('passed','finite','nonnegative','pinned','padding_zero')}
        flags.update(row_marginal_linf=torch.zeros(count,dtype=torch.float64),column_marginal_linf=torch.zeros(count,dtype=torch.float64))
        out={}
        for i,name in enumerate(M.TRANSPORT):
            cm=torch.full((count,),.1+i*.01,dtype=torch.float64); cg=cm+.02
            out[name]=dict(coupling=T.clone(),C_M=cm,C_G=cg,E=.5*(cm+cg),gate=flags,diagnostics={})
        return out


def fixture(root):
    n=114; scene=np.asarray(['scene0000_00']*57+['scene0001_00']*57)
    labels=np.tile(np.arange(57,dtype=np.int64),2); rooms=np.asarray([str(s)[:9] for s in scene])
    p0=np.full((n,57),.1/56,np.float32); p0[np.arange(n),labels]=.9
    ids=np.asarray([np.arange(57,65) if i<57 else np.arange(8) for i in range(n)],np.int64)
    c=dict(query_row=np.arange(n,dtype=np.int64),candidate_row=ids,sim=np.zeros((n,8),np.float64),source_p0=p0,scene=scene,point_id=np.arange(n,dtype=np.int64),coord=np.zeros((n,3),np.float32))
    x=dict(coord=np.zeros((n,33,3),np.float32),normal=np.ones((n,33,3),np.float64),valid_count=np.full(n,33,np.int32))
    bank=Path(root)/'bank.npz'; np.savez_compressed(bank,label=labels,scene=scene,point_id=c['point_id'],coord=c['coord'])
    meta=dict(allowed_labels_by_scene={str(s):list(range(57)) for s in scene})
    return SimpleNamespace(bank=str(bank)),c,x,rooms,meta,labels


class SupportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.a,self.c,self.x,self.rooms,self.meta,self.y=fixture(self.root)
        self.out=self.root/'out'; self.out.mkdir(); self.terminal=M.Terminal(self.out)
    def tearDown(self): self.tmp.cleanup()
    def matching_seal(self):
        (self.out/'match').write_bytes(b'synthetic matching')
        M.write(self.out/'matching_seal.json',dict(status='sealed',labels_interpreted=False,inputs={'fixture':'fixed'},files={'match':M.sha(self.out/'match')}))

    def test_01_interface_fixed_settings_and_no_real_execution(self):
        source=Path(M.__file__).read_text(encoding='utf-8'); tree=ast.parse(source,feature_version=(3,8))
        self.assertLessEqual(len(source.splitlines()),450); self.assertEqual((M.BATCH,M.BUDGET),(512,600))
        self.assertEqual(M.BRANCHES,('source','direct','uniform','OT','radial_OT','relation_shuffle','FGW'))
        self.assertIn('torch.cuda.init(); torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats(0)',source)
        self.assertNotIn('CUDA_VISIBLE_DEVICES\']=\'\'',source)
        self.assertEqual(len([x for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='evaluate_after_seal']),1)
        for i in (0,511,512,911):
            p=M.sattolo(20261107+i); self.assertEqual(p[0],0)
            np.testing.assert_array_equal(np.sort(p),np.arange(33)); self.assertTrue(np.all(p[1:]!=np.arange(1,33)))
            np.testing.assert_array_equal(p,M.sattolo(20261107+i))

    def test_02_matching_full_coverage_and_no_labels(self):
        op=MockOps()
        with mock.patch.object(M,'labels_at',side_effect=AssertionError('matching read labels')):
            arrays,receipts=M.match_all(self.c,self.x,op,self.terminal,torch,device='cpu')
        self.assertEqual([x[0] for x in op.calls],[512,400]); self.assertEqual([(r['start'],r['stop']) for r in receipts],[(0,512),(512,912)])
        np.testing.assert_array_equal(arrays['pair_ordinal'].ravel(),np.arange(912))
        self.assertEqual(arrays['E'].shape,(5,114,8)); self.assertNotIn('coupling',arrays)
        np.testing.assert_allclose(arrays['E'],.5*(arrays['C_M']+arrays['C_G']))
        np.testing.assert_array_equal(op.calls[1][1][0],M.sattolo(20261107+512))
        self.assertTrue(all(len(v['coupling_sha256'])==64 for r in receipts for v in r['branches'].values()))
        self.assertTrue(np.all(arrays['E'][3]>.13))  # shuffled own returned energy is preserved

    def test_03_mask_streaming_seal_order_and_held_independence(self):
        with self.assertRaises(FileNotFoundError): M.predict_folds(self.a.bank,self.c,self.rooms,self.meta,np.zeros((5,114,8)),self.out,self.terminal)
        self.matching_seal(); reader=M.labels_at; masks=[]
        def checked(bank,mask):
            masks.append(mask.copy()); self.assertTrue((self.out/'matching_seal.json').exists())
            self.assertFalse((self.out/'prediction_seal.json').exists()); self.assertEqual(len(np.unique(self.rooms[mask])),1)
            return reader(bank,mask)
        with mock.patch.object(M,'labels_at',side_effect=checked):
            M.predict_folds(self.a.bank,self.c,self.rooms,self.meta,np.zeros((5,114,8)),self.out,self.terminal)
        first=M.load(self.out/'predictions.npz')['prob']; self.assertEqual(len(masks),2)
        changed=self.y.copy(); changed[:57]=np.roll(changed[:57],1); np.savez_compressed(self.a.bank,label=changed)
        M.predict_folds(self.a.bank,self.c,self.rooms,self.meta,np.zeros((5,114,8)),self.out,self.terminal)
        np.testing.assert_array_equal(first[:,:57],M.load(self.out/'predictions.npz')['prob'][:,:57])
        np.testing.assert_array_equal(reader(self.a.bank,np.arange(114)%3==0),changed[np.arange(114)%3==0])

    def test_04_room_max_all_room_denominator_fusion_and_authorization(self):
        y=np.r_[np.arange(57),0,0,0]; rooms=np.r_[np.full(57,'a'),['b','b','c']]
        local=np.asarray([[0,57,58,1,2,3,4,5]])
        pair=np.broadcast_to(np.asarray([.9,.8,.2,.5,.5,.5,.5,.5]),(6,1,8)).copy()
        score=M.room_scores(y,rooms,local,pair); self.assertAlmostEqual(score[0,0,0],(.9+.8)/3)
        with self.assertRaises(ValueError): M.room_scores(np.arange(56),np.full(56,'a'),local,pair)
        self.matching_seal(); M.predict_folds(self.a.bank,self.c,self.rooms,self.meta,np.zeros((5,114,8)),self.out,self.terminal)
        pred=M.load(self.out/'predictions.npz'); scores=M.load(self.out/'scores.npz')
        self.assertEqual(pred['prob'][0].tobytes(),self.c['source_p0'].tobytes())
        expected=self.c['source_p0'].astype(np.float64)*(1+scores['class_evidence'][0]); expected/=expected.sum(1,keepdims=True)
        np.testing.assert_array_equal(pred['prob'][1],expected.astype(np.float32)); self.assertEqual(set(pred['fold_id']),{0,1})
        self.meta['allowed_labels_by_scene']['scene0001_00']=[]
        with self.assertRaisesRegex(ValueError,'unauthorized'): M.predict_folds(self.a.bank,self.c,self.rooms,self.meta,np.zeros((5,114,8)),self.out,self.terminal)

    def test_05_two_seals_precede_only_full_evaluation_and_bind_hashes(self):
        self.matching_seal(); M.predict_folds(self.a.bank,self.c,self.rooms,self.meta,np.zeros((5,114,8)),self.out,self.terminal)
        with mock.patch.object(M,'labels_at',side_effect=AssertionError('unsealed evaluation')):
            with self.assertRaises(FileNotFoundError): M.evaluate_after_seal(self.a.bank,self.out,self.rooms)
        M.write(self.out/'prediction_seal.json',dict(status='sealed',inputs={'fixture':'fixed'},matching_seal_sha256=M.sha(self.out/'matching_seal.json'),files={n:M.sha(self.out/n) for n in ('predictions.npz','scores.npz')}))
        reader=M.labels_at; calls=[]
        def checked(bank,mask): calls.append(mask.copy()); self.assertTrue(mask.all()); return reader(bank,mask)
        with mock.patch.object(M,'labels_at',side_effect=checked): result=M.evaluate_after_seal(self.a.bank,self.out,self.rooms)
        self.assertEqual(len(calls),1); self.assertEqual(result['decision'],'stop')
        with (self.out/'scores.npz').open('ab') as stream: stream.write(b'tamper')
        with mock.patch.object(M,'labels_at',side_effect=AssertionError('tampered evaluation')):
            with self.assertRaisesRegex(ValueError,'changed'): M.evaluate_after_seal(self.a.bank,self.out,self.rooms)

    def test_06_metrics_all_gates_and_best_control_tie(self):
        y=np.r_[np.zeros(101,np.int64),np.arange(1,57)]; rooms=np.r_[np.full(100,'a'),['b'],np.full(56,'a')]
        pred=np.tile(y,(7,1)); pred[:,100]=1
        result=M.evaluate(y,rooms,pred); self.assertEqual(result['best_control'],'direct')
        self.assertAlmostEqual(result['results']['source']['class_accuracy'][0],.5)
        self.assertFalse(result['performance_gates_passed']); self.assertEqual(result['decision'],'stop')
        y=np.tile(np.arange(57),2); rooms=np.repeat(['a','b'],57); pred=np.tile(y,(7,1))
        pred[:6,:57]=(pred[:6,:57]+1)%57; result=M.evaluate(y,rooms,pred)
        self.assertTrue(result['performance_gates_passed']); self.assertEqual(result['decision'],'probe_pass')
        pred[5]=pred[6]; result=M.evaluate(y,rooms,pred)
        self.assertEqual(result['best_control'],'relation_shuffle'); self.assertFalse(result['performance_gates']['versus_best_control'])

    def test_07_single_attempt_numerical_failure_and_three_terminal_writes(self):
        op=MockOps(); original=op.solve_pair_batch
        def bad(*args,**kwargs):
            r=original(*args,**kwargs); r['FGW']['gate']['passed'][0]=False; return r
        op.solve_pair_batch=bad
        with self.assertRaisesRegex(ValueError,'hard gate'): M.match_all(self.c,self.x,op,self.terminal,torch,device='cpu')
        self.assertEqual(len(op.calls),1)
        writer=M.write; calls=[]
        def failing(path,value):
            calls.append(Path(path).name)
            if Path(path).name=='run.json': raise OSError('synthetic terminal write failure')
            writer(path,value)
        with mock.patch.object(M,'write',side_effect=failing):
            with self.assertRaises(OSError): self.terminal.finish({},ValueError('synthetic numerical failure'))
        self.assertEqual(calls,['summary.json','run.json','progress.json']); self.assertEqual(M.read(self.out/'summary.json')['status'],'failed')
        timeout=M.Terminal(self.out)
        with mock.patch.object(M.os,'_exit') as exit_call: timeout.expire()
        exit_call.assert_called_once_with(2); self.assertEqual(M.read(self.out/'progress.json')['status'],'timeout')
        argv=[]
        for k in ('candidate-dir','context-dir','bank','bank-manifest','operators'): argv+=['--'+k,'unused']
        argv+=['--out-dir',str(self.out)]
        with self.assertRaisesRegex(ValueError,'fresh output'): M.main(argv)

    def test_08_same_worker_chain_seals_before_any_labels_and_complete_identity(self):
        op=MockOps(); paths={'bank':Path(self.a.bank)}; identity={'bank':M.sha(self.a.bank)}; events=[]; reader=M.labels_at
        def checked(bank,mask):
            events.append('full_labels' if mask.all() else 'train_labels')
            self.assertTrue((self.out/'matching_seal.json').exists())
            if mask.all(): self.assertTrue((self.out/'prediction_seal.json').exists())
            else: self.assertFalse((self.out/'prediction_seal.json').exists())
            return reader(bank,mask)
        def matcher(c,x,terminal): events.append('match'); return M.match_all(c,x,op,terminal,torch,device='cpu')
        loaded=(self.c,self.x,self.rooms,self.meta,paths,identity)
        with mock.patch.object(M,'load_inputs',return_value=loaded),mock.patch.object(M,'labels_at',side_effect=checked):
            result=M.execute(self.a,self.out,self.terminal,matcher,{'fixture':'CPU mock only'})
        self.assertEqual(events,['match','train_labels','train_labels','full_labels']); self.assertEqual(result['decision'],'stop')
        data=M.load(self.out/'predictions.npz'); self.assertEqual(data['prob'].shape,(7,114,57))
        np.testing.assert_array_equal(data['query_row'],np.arange(114)); self.assertEqual(M.read(self.out/'cost.json')['pair_count'],912)
        M.verify_seal(self.out,'matching_seal.json'); M.verify_seal(self.out,'prediction_seal.json')
        self.terminal.finish(result); self.assertTrue(M.read(self.out/'summary.json')['completed'])
        self.assertFalse(M.read(self.out/'summary.json')['automatic_next_stage'])
        Path(self.a.bank).write_bytes(b'changed input')
        with self.assertRaisesRegex(ValueError,'SHA mismatch'): M.bind_inputs(paths,identity)

if __name__=='__main__': unittest.main()
