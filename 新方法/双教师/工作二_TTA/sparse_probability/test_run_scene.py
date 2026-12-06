#!/usr/bin/env python3
"""Seven CPU mock checks for sealed sparse-graph scene prediction; no real data or GT."""
import copy
import importlib.util
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

SPEC=importlib.util.spec_from_file_location('sparse_scene_under_test',Path(__file__).with_name('run_scene.py'))
M=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)


def pack(value):
    arrays={}
    def visit(v):
        if isinstance(v,dict): return {'dict':{k:visit(v[k]) for k in sorted(v)}}
        if isinstance(v,list): return {'list':[visit(x) for x in v]}
        a=np.asarray(v); key='array_%05d'%len(arrays); arrays[key]=a
        return {'array':key,'scalar':not isinstance(v,(np.ndarray,np.generic))}
    arrays['_structure_json']=np.asarray(json.dumps(visit(value),sort_keys=True)); return arrays


class MockTensor:
    def __init__(self,v): self.v=np.asarray(v)
    def clone(self): return MockTensor(self.v.copy())
    def detach(self): return self
    def cpu(self): return self
    def contiguous(self): return self
    def numpy(self): return self.v


class MockTorch:
    __version__,float64='mock-cpu','float64'; version=SimpleNamespace(cuda=None)
    def __init__(self):
        self.generator=random.Random(4); self.threads,self.interop,self.dtype=6,3,'float32'; self.deterministic,self.warn=False,False
        self.backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True,enabled=True,benchmark=True,deterministic=False))
    def get_rng_state(self): return MockTensor(np.asarray(self.generator.getstate()[1],np.uint64))
    def set_rng_state(self,v): self.generator.setstate((3,tuple(map(int,v.numpy())),None))
    def get_num_threads(self): return self.threads
    def set_num_threads(self,v): self.threads=v
    def get_num_interop_threads(self): return self.interop
    def set_num_interop_threads(self,v): self.interop=v
    def get_default_dtype(self): return self.dtype
    def set_default_dtype(self,v): self.dtype=v
    def are_deterministic_algorithms_enabled(self): return self.deterministic
    def is_deterministic_algorithms_warn_only_enabled(self): return self.warn
    def use_deterministic_algorithms(self,v,warn_only=False): self.deterministic,self.warn=v,warn_only


class MockBase:
    def __init__(self): self.fits=0
    def prepare_head(self,raw,device='cpu'): return {k:v.copy() for k,v in raw.items()}
    def fit_one(self,*args,**kwargs): self.fits+=1; raise AssertionError('must not fit')
    def predict(self,feat,p0,state,head):
        delta=np.full_like(feat,float(state['A'][0,0]),dtype=np.float64)
        if not np.any(state['A']): prob=p0.copy()
        else:
            score=np.arange(57,dtype=np.float64)[None,:]*float(state['A'][0,0]); weight=p0.astype(np.float64)*np.exp(score); prob=weight/weight.sum(1,keepdims=True)
        return dict(prob=prob,delta=delta)


class MockGraph:
    def __init__(self,isolated=False): self.isolated=isolated; self.builds=0; self.pool_calls=[]
    def pool_geometry(self,coord,feat):
        n=len(coord); inverse=np.arange(n,dtype=np.int64)%3; count=np.bincount(inverse,minlength=3).astype(np.int64)
        return dict(voxel_key=np.arange(9,dtype=np.int64).reshape(3,3),inverse=inverse,node_coord=np.zeros((3,3)),
                    node_feat=np.ones((3,256))/16,node_count=count)
    def build_graph(self,pool):
        self.builds+=1; graph=copy.deepcopy(pool)
        graph.update(csr_indptr=np.asarray([0,0,0,0] if self.isolated else [0,1,2,2],np.int64),
            csr_indices=np.asarray([] if self.isolated else [1,0],np.int64),csr_weight=np.asarray([] if self.isolated else [1.,1.],np.float64),
            unique_edge=np.empty((0,2),np.int64) if self.isolated else np.asarray([[0,1]],np.int64),sigma2=np.asarray(1.),
            isolated_mask=np.asarray([True,True,True] if self.isolated else [False,False,True]),
            isolated_count=np.asarray(3 if self.isolated else 1),degree=np.asarray([0,0,0] if self.isolated else [1,1,0],np.int64),
            undirected_edge_count=np.asarray(0 if self.isolated else 1),row_sum_max_error=np.asarray(0.),underflow_edge_count=np.asarray(0))
        return graph
    def pool_probability(self,q,inverse,node_count):
        self.pool_calls.append(node_count.copy()); result=np.zeros((len(node_count),57),np.float64); np.add.at(result,inverse,q); return result/node_count[:,None]
    def propagate(self,node,graph,lam,steps):
        current=node.copy(); isolated=graph['isolated_mask']; message=np.zeros_like(node); trace=[]
        for i in range(steps):
            if not np.all(isolated): message[0]=current[1]; message[1]=current[0]
            current=self._anchor(node,message,lam,isolated); trace.append(dict(step=i+1,max_change=0.,max_row_error=0.))
        return dict(node_prob=current,message=message,trace=trace)
    @staticmethod
    def _anchor(q,message,lam,isolated):
        logits=np.full(q.shape,-np.inf,np.float64); np.log(q,out=logits,where=q>0); logits+=lam*message
        weight=np.exp(logits-logits.max(1,keepdims=True)); result=weight/weight.sum(1,keepdims=True); result[isolated]=q[isolated]; return result
    def lift_probability(self,q,inverse,message,lam,isolated):
        if lam==0 or not np.any(message): return q.copy()
        return self._anchor(q.astype(np.float64),message[inverse],lam,isolated[inverse])


def state(seed): return dict(A=np.full((16,256),seed*1e-5),mu=np.zeros(256),s=np.asarray(1.),U=np.zeros((256,16)),P=np.eye(256),
    head_order=np.arange(57,dtype=np.int64),branch='unconstrained',seed=seed)


def query(n=19):
    rng=np.random.Generator(np.random.PCG64(9)); p0=np.full((n,57),1./56,np.float32); p0[:,-1]=0.
    p0[2,0]+=np.float32(1e-6)  # Within p0 tolerance; isolated rows must not be renormalized.
    return dict(point_id=np.arange(n,dtype=np.int64),coord=rng.normal(size=(n,3)).astype(np.float32),feat=rng.normal(size=(n,256)).astype(np.float32),prob=p0)


def baseline(q,states,base,head,scene):
    pred=np.empty((5,len(q['point_id'])),np.uint8); pred[0]=q['prob'].argmax(1)
    for seed,slot in ((42,1),(43,3)):
        half=copy.deepcopy(states[seed]); half['A']*=.5; full=states[seed]
        pred[slot]=base.predict(q['feat'],q['prob'],half,head)['prob'].argmax(1); pred[slot+1]=base.predict(q['feat'],q['prob'],full,head)['prob'].argmax(1)
    return dict(scene=np.asarray(scene),point_id=q['point_id'].copy(),pred=pred,branches=np.asarray(M.OLD_BRANCHES))


class SparseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name); self.out=self.root/'out'; self.out.mkdir(); self.terminal=M.Terminal(self.out)
        self.states={seed:state(seed) for seed in M.SEEDS}; self.head={'base_proto':np.ones((12,256),np.float32)}; self.base=MockBase()
    def tearDown(self): self.tmp.cleanup()

    def test_01_graph_counts_CSR_and_isolation(self):
        q=query(); op=MockGraph(); graph=op.build_graph(op.pool_geometry(q['coord'],q['feat'])); gate=M.graph_gate(graph,q)
        self.assertEqual(gate['node_count'],3); self.assertEqual(gate['isolated_nodes'],1); self.assertEqual(gate['undirected_edge_count'],1)
        bad=copy.deepcopy(graph); bad['csr_indices'][0]=0
        with self.assertRaisesRegex(ValueError,'self edge'): M.graph_gate(bad,q)
        bad=copy.deepcopy(graph); bad['node_count'][0]+=1
        with self.assertRaisesRegex(ValueError,'node counts'): M.graph_gate(bad,q)
        bad=copy.deepcopy(graph); bad['csr_weight'][0]=.5
        with self.assertRaisesRegex(ValueError,'row sums'): M.graph_gate(bad,q)

    def test_02_fp32_isolated_not_renormalized_and_active_is_normalized(self):
        q=query(3)['prob'].astype(np.float64); q[2,0]+=1e-6; isolated=np.asarray([False,False,True])
        active=q.copy(); active[:2]/=active[:2].sum(1,keepdims=True)
        M.probability_gate(active,q,isolated); self.assertEqual(active[2].tobytes(),q[2].tobytes())
        normalized=active.copy(); normalized[2]/=normalized[2].sum()
        with self.assertRaisesRegex(ValueError,'retain'): M.probability_gate(normalized,q,isolated)
        active[0,0]*=.5
        with self.assertRaisesRegex(ValueError,'normalization'): M.probability_gate(active,q,isolated)

    def test_03_three_unaries_fifteen_branches_share_graph_and_baseline(self):
        q=query(); op=MockGraph(); graph=op.build_graph(op.pool_geometry(q['coord'],q['feat'])); old=baseline(q,self.states,self.base,self.head,'scene0100_00')
        before=M.fingerprint((q,graph,self.states,self.head)); pred,sample,checks,costs=M.graph_predict('scene0100_00',q,old,graph,op,self.base,self.head,self.states,MockTorch(),self.terminal,device='cpu')
        self.assertEqual(pred.shape,(15,len(q['point_id']))); self.assertEqual(sample['prob'].shape,(15,16,57)); self.assertEqual(len(costs),3)
        self.assertTrue(checks['no_graph_matches_sealed_baseline']); self.assertEqual(op.builds,1); self.assertEqual(len(op.pool_calls),3)
        self.assertTrue(all(v.shape==(3,) for v in op.pool_calls)); self.assertEqual(before,M.fingerprint((q,graph,self.states,self.head))); self.assertEqual(self.base.fits,0)
        bad=copy.deepcopy(old); bad['pred'][1,0]=(bad['pred'][1,0]+1)%57
        with self.assertRaisesRegex(ValueError,'no_graph argmax'): M.graph_predict('scene0100_00',q,bad,graph,op,self.base,self.head,self.states,MockTorch(),self.terminal,device='cpu')

    def test_04_all_isolated_and_lambda_zero_preserve_original_bytes(self):
        q=query(); op=MockGraph(isolated=True); graph=op.build_graph(op.pool_geometry(q['coord'],q['feat'])); old=baseline(q,self.states,self.base,self.head,'scene0100_00')
        pred,sample,checks,costs=M.graph_predict('scene0100_00',q,old,graph,op,self.base,self.head,self.states,MockTorch(),self.terminal,device='cpu')
        for i in range(3):
            for offset in range(1,5): np.testing.assert_array_equal(pred[i*5],pred[i*5+offset])
        self.assertEqual(sample['prob'][0].tobytes(),q['prob'][:16].astype(np.float64).tobytes())
        direct=op.lift_probability(q['prob'],graph['inverse'],np.zeros((3,57)),0.,graph['isolated_mask'])
        self.assertEqual(direct.dtype,np.float32); self.assertEqual(direct.tobytes(),q['prob'].tobytes())

    def test_05_dev_and_baseline_seals_tamper_rejection(self):
        dev=self.root/'dev'; dev.mkdir(); head=dev/'head_state.npz'; np.savez(head,base_proto=self.head['base_proto']); files={head.name:M.sha(head)}
        for seed in M.SEEDS:
            path=dev/('state_%d_full.npz'%seed); fit=dict(state=self.states[seed],diagnostics=dict(updates=200),trace=[dict(step=i) for i in range(201)])
            M.write(path,pack(fit),arrays=True); files[path.name]=M.sha(path)
        devseal=dict(schema_version=1,status='sealed',branches=list(M.OLD_BRANCHES),query_labels_read=False,
            inputs=dict(reference_operators=M.OPS_SHA,head_state=M.sha(head),bank=M.BANK_SHA,bank_manifest=M.BANK_MANIFEST_SHA,source_cache=M.SOURCE_SHA),files=files)
        (dev/'prediction_seal.json').write_text(json.dumps(devseal),encoding='utf-8')
        with mock.patch.multiple(M,DEV_SHA=M.sha(dev/'prediction_seal.json'),HEAD_SHA=M.sha(head)):
            _,states,_=M.verify_dev(dev,M.DEV_SHA,self.terminal.check); self.assertEqual(set(states),{42,43})
            (dev/'state_42_full.npz').write_bytes(b'tamper')
            with self.assertRaisesRegex(ValueError,'changed'): M.verify_dev(dev,M.DEV_SHA,self.terminal.check)
        baseline_root=self.root/'baseline'; baseline_root.mkdir(); names=['scene0100_00']; path=baseline_root/'predictions_scene0100_00.npz'; np.savez(path,placeholder=np.zeros(1))
        inputs=dict(scene_plan='a'*64,cache='b'*64,dev_predictions='c'*64)
        seal=dict(schema_version=1,status='sealed',branches=list(M.OLD_BRANCHES),query_labels_read=False,evaluation_performed=False,
            inputs=dict(inputs,reference_operators=M.OPS_SHA),files={path.name:M.sha(path)},scene_predictions=[dict(scene=names[0],path=path.name,sha256=M.sha(path))])
        (baseline_root/'prediction_seal.json').write_text(json.dumps(seal),encoding='utf-8')
        with mock.patch.object(M,'BASELINE_SHA',M.sha(baseline_root/'prediction_seal.json')):
            M.verify_baseline(baseline_root,M.BASELINE_SHA,names,inputs,self.terminal.check); path.write_bytes(b'tamper')
            with self.assertRaisesRegex(ValueError,'changed'): M.verify_baseline(baseline_root,M.BASELINE_SHA,names,inputs,self.terminal.check)

    def test_06_twelve_scenes_output_schema_and_graph_one_per_scene(self):
        cache=self.root/'cache'; baseline_root=self.root/'baseline'; cache.mkdir(); baseline_root.mkdir(); records=[]; oldrows=[]
        for i in range(12):
            scene='scene%04d_00'%(100+i); folder=cache/'scenes'/scene; folder.mkdir(parents=True); q=query(17+i)
            np.savez(folder/'query.npz',**q); records.append(dict(scene=scene,points=len(q['point_id']),query_sha256=M.sha(folder/'query.npz')))
            path=baseline_root/('predictions_'+scene+'.npz'); np.savez(path,**baseline(q,self.states,self.base,self.head,scene))
            oldrows.append(dict(scene=scene,n_points=len(q['point_id']),path=path.name,sha256=M.sha(path)))
        data=dict(states=self.states,head=self.head,cache={'scenes':records},cache_root=cache,baseline={'scene_predictions':oldrows},baseline_root=baseline_root)
        op=MockGraph(); torch=MockTorch(); initial=M.fingerprint(M.rng_capture(torch,False)); backend=M.backend_capture(torch)
        with mock.patch.object(M,'CHUNK',7),mock.patch.object(self.base,'fit_one',side_effect=AssertionError('no fit')), \
             mock.patch.object(torch,'set_num_interop_threads',side_effect=AssertionError('interop mutated')):
            with M.runtime_scope(torch,self.terminal,device='cpu'): result=M.predict_scenes(data,self.terminal,op,self.base,torch,device='cpu')
        self.assertEqual(len(result),12); self.assertEqual(op.builds,12); self.assertEqual(M.fingerprint(M.rng_capture(torch,False)),initial); self.assertEqual(M.backend_capture(torch),backend)
        for row in result:
            with np.load(self.out/row['path'],allow_pickle=False) as f:
                self.assertEqual(set(f.files),{'scene','point_id','pred','branches'}); self.assertEqual(f['pred'].dtype,np.uint8); self.assertEqual(f['pred'].shape,(15,row['n_points']))
                self.assertEqual(tuple(f['branches']),M.BRANCHES)
            self.assertTrue((self.out/('graph_statistics_'+row['scene']+'.json')).exists())

    def test_07_snapshot_required_before_terminal_and_cleanup_failure(self):
        out=self.root/'sealed'; out.mkdir(); terminal=M.Terminal(out); rows=[]
        for i in range(12):
            scene='scene%04d_00'%(100+i); name='predictions_'+scene+'.npz'; terminal.put(name,dict(scene=np.asarray(scene),point_id=np.arange(1,dtype=np.int64),pred=np.zeros((15,1),np.uint8),branches=np.asarray(M.BRANCHES)),True)
            rows.append(dict(scene=scene,n_points=1,path=name,sha256=M.sha(out/name)))
        M.write(out/'prediction_seal.json',dict(schema_version=1,status='sealed',branches=list(M.BRANCHES),query_labels_read=False,
            inputs=dict(scene_plan='a'*64,dev_predictions='b'*64,cache='c'*64,baseline_predictions='d'*64),files={r['path']:r['sha256'] for r in rows},scene_predictions=rows))
        self.assertTrue(terminal.finish(dict(fit_count=0,scene_count=12))); record=json.loads((out/'summary.json').read_text())
        self.assertFalse(record['query_labels_read']); self.assertFalse(record['evaluation_performed']); self.assertEqual(record['fit_count'],0)
        (out/rows[0]['path']).write_bytes(b'tamper')
        with self.assertRaisesRegex(ValueError,'changed'): M.verify_output(out)
        torch=MockTorch(); before=M.fingerprint(M.rng_capture(torch,False)); original=self.terminal.put; primary=None
        def broken(name,*args,**kwargs):
            if name=='restoration.json': raise OSError('secondary fixture')
            return original(name,*args,**kwargs)
        try:
            with mock.patch.object(self.terminal,'put',side_effect=broken):
                with M.runtime_scope(torch,self.terminal,device='cpu'):
                    random.random(); np.random.random(); torch.generator.random(); raise RuntimeError('primary fixture')
        except RuntimeError as error: primary=error
        self.assertEqual(M.fingerprint(M.rng_capture(torch,False)),before); self.assertFalse(self.terminal.finish({},primary))
        result=json.loads((self.out/'summary.json').read_text()); self.assertIn('primary fixture',result['primary_error']['traceback'])
        self.assertTrue(any('secondary fixture' in s for s in result['secondary_errors']))


if __name__=='__main__': unittest.main()
