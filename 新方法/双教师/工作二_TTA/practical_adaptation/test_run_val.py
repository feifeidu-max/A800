#!/usr/bin/env python3
"""Six CPU-only mock tests for no-fit validation inference; no real cache or GT."""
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

SPEC=importlib.util.spec_from_file_location('practical_val_under_test',Path(__file__).with_name('run_val.py'))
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


class MockOps:
    def __init__(self): self.predict_calls=0
    def prepare_head(self,raw,device='cpu'): return {k:v.copy() for k,v in raw.items()}
    def fit_one(self,*args,**kwargs): raise AssertionError('validation worker must not fit')
    def predict(self,feat,p0,state,head):
        self.predict_calls+=1; q=feat.astype(np.float64); delta=np.full_like(q,float(state['A'][0,0]))
        if not np.any(state['A']): prob=p0.copy()
        else:
            score=np.arange(57,dtype=np.float64)[None,:]*float(state['A'][0,0]); weight=p0.astype(np.float64)*np.exp(score)
            prob=weight/weight.sum(1,keepdims=True)
        return dict(prob=prob,delta=delta)


def state(seed):
    return dict(A=np.full((16,256),seed*1e-5),mu=np.zeros(256),s=np.asarray(1.),U=np.zeros((256,16)),P=np.eye(256),
                head_order=np.arange(57,dtype=np.int64),branch='unconstrained',seed=seed)


def fixture(root):
    dev=root/'dev'; dev.mkdir(); files={}; head=dev/'head_state.npz'; np.savez(head,base_proto=np.ones((12,256),np.float32))
    files[head.name]=M.sha(head)
    for seed in M.SEEDS:
        path=dev/('state_%d_full.npz'%seed); fit=dict(state=state(seed),diagnostics=dict(updates=200),trace=[dict(step=i) for i in range(201)])
        M.write(path,pack(fit),arrays=True); files[path.name]=M.sha(path)
    dummy=dev/'prior_predictions.npz'; np.savez(dummy,pred=np.zeros(1,np.uint8)); files[dummy.name]=M.sha(dummy)
    devseal=dict(schema_version=1,status='sealed',branches=list(M.BRANCHES),query_labels_read=False,
        inputs=dict(reference_operators=M.OPS_SHA,head_state=M.sha(head),bank=M.BANK_SHA,bank_manifest=M.BANK_MANIFEST_SHA,source_cache=M.SOURCE_CACHE_SHA),files=files)
    (dev/'prediction_seal.json').write_text(json.dumps(devseal),encoding='utf-8')
    cache=root/'cache'; cache.mkdir(); (cache/'runtime.json').write_text('{}'); cachefiles={'runtime.json':M.sha(cache/'runtime.json')}
    generator=np.random.Generator(np.random.PCG64(20)); plan=[]; records=[]; protocol_sha='a'*64; plan_sha='b'*64
    for i in range(12):
        scene='scene%04d_00'%(100+i); folder=cache/'scenes'/scene; folder.mkdir(parents=True); n=17+i
        p0=np.full((n,57),1./56,np.float32); p0[:,-1]=0.
        query=dict(point_id=np.arange(n,dtype=np.int64),coord=generator.normal(size=(n,3)).astype(np.float32),
                   feat=generator.normal(size=(n,256)).astype(np.float32),prob=p0)
        np.savez(folder/'query.npz',**query); qsha=M.sha(folder/'query.npz'); coord_sha=('%064x'%(i+1))
        item=dict(scene=scene,physical_room=scene[:9],geometry={'coord':{'path':'/unread/coord.npy','sha256':coord_sha}}); plan.append(item)
        seed=int(M.json_sha([20261106,'val',scene])[:8],16)
        checks=dict(same_forward=True,query_gt_loaded=False,point_id_is_raw_row=True,amp=False,scene_seed=seed,raw_points=n,min_point_visits=1)
        commit=dict(status='committed',scene=scene,physical_room=scene[:9],split='val',query_sha256=qsha,points=n,seed=seed,source_seed=20261106,
            model_state_sha256=M.MODEL_SHA,labels_read=False,query_gt_loaded=False,coord_bitwise_equal=True,extractor_checks=checks,
            geometry_sha256_before={'coord':coord_sha},geometry_sha256_after={'coord':coord_sha})
        (folder/'commit.json').write_text(json.dumps(commit),encoding='utf-8'); csha=M.sha(folder/'commit.json')
        cachefiles['scenes/'+scene+'/query.npz']=qsha; cachefiles['scenes/'+scene+'/commit.json']=csha
        records.append(dict(scene=scene,points=n,query_sha256=qsha,commit_sha256=csha))
    identity=dict(plan_sha256=plan_sha,protocol_sha256=protocol_sha,extractor_sha256=M.EXTRACTOR_SHA,config_sha256=M.CONFIG_SHA,
        checkpoint_sha256=M.CHECKPOINT_SHA,registration_sha256=M.REGISTRATION_SHA,model_state_sha256=M.MODEL_SHA,source_seed=20261106,split='val')
    cacheseal=dict(schema_version=1,status='sealed',cache_kind='source_val_development',scene_count=12,scene_list=[p['scene'] for p in plan],
        labels_read=False,query_gt_loaded=False,input_identity=identity,input_identity_sha256=M.json_sha(identity),model_state_before=M.MODEL_SHA,
        model_state_after=M.MODEL_SHA,scenes=records,files=cachefiles)
    (cache/'cache_seal.json').write_text(json.dumps(cacheseal),encoding='utf-8')
    plan_data=dict(schema_version=1,partition='validation_development',split='val',source_seed=20261106,num_classes=57,num_base=12,
        bank_manifest_sha256=M.BANK_MANIFEST_SHA,excluded_support_room_count=191,excluded_locked_rooms=['scene0001'],scenes=plan,
        labels_read=False,selection_used_labels=False,selection_used_predictions=False)
    return SimpleNamespace(dev=dev,devseal=devseal,cache=cache,cacheseal=cacheseal,plan=plan_data,plan_sha=plan_sha,protocol_sha=protocol_sha)


class ValTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name); self.fx=fixture(self.root)
        self.out=self.root/'out'; self.out.mkdir(); self.terminal=M.Terminal(self.out)
        self.patch=mock.patch.multiple(M,DEV_SEAL_SHA=M.sha(self.fx.dev/'prediction_seal.json'),HEAD_SHA=self.fx.devseal['files']['head_state.npz'])
        self.patch.start()
    def tearDown(self): self.patch.stop(); self.tmp.cleanup()
    def dev(self): return M.verify_dev(self.fx.dev,M.DEV_SEAL_SHA,self.terminal.check)
    def cache(self): return M.verify_cache(self.fx.cache,M.sha(self.fx.cache/'cache_seal.json'),self.fx.plan['scenes'],self.fx.plan_sha,self.fx.protocol_sha,self.terminal.check)

    def test_01_dev_all_files_verified_states_and_tamper(self):
        seal,states,head=self.dev(); self.assertEqual(set(states),{42,43}); self.assertEqual(head['base_proto'].shape,(12,256))
        self.assertEqual(states[42]['branch'],'unconstrained'); self.assertEqual(len(seal['files']),4)
        (self.fx.dev/'prior_predictions.npz').write_bytes(b'tamper')
        with self.assertRaisesRegex(ValueError,'changed'): self.dev()

    def test_02_cache_plan_commit_and_no_geometry_or_GT_read(self):
        self.assertEqual(len(M.validate_plan(self.fx.plan)),12); seal=self.cache(); self.assertEqual(len(seal['scenes']),12)
        self.assertFalse(Path('/unread/coord.npy').exists())
        bad=copy.deepcopy(self.fx.plan); bad['scenes'][0]['physical_room']='scene9999'
        with self.assertRaisesRegex(ValueError,'inventory'): M.validate_plan(bad)
        bad=copy.deepcopy(self.fx.plan['scenes']); bad[0]['geometry']['coord']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'coordinate'): M.verify_cache(self.fx.cache,M.sha(self.fx.cache/'cache_seal.json'),bad,self.fx.plan_sha,self.fx.protocol_sha,self.terminal.check)
        with self.assertRaisesRegex(ValueError,'recipe'): M.verify_cache(self.fx.cache,M.sha(self.fx.cache/'cache_seal.json'),self.fx.plan['scenes'],self.fx.plan_sha,'c'*64,self.terminal.check)

    def test_03_half_parameter_zero_anchor_and_query_chunk_reverse(self):
        _,states,head=self.dev(); scene=self.fx.plan['scenes'][0]['scene']; query=M.load_npz(self.fx.cache/'scenes'/scene/'query.npz')
        M.query_gate(query,len(query['point_id'])); op=MockOps(); sample,checks=M.sample_gate(op,query,head,states)
        self.assertEqual(sample['prob'].shape,(5,16,57)); self.assertEqual(sample['source_prob'].dtype,np.float32)
        np.testing.assert_allclose(sample['delta'][1],sample['delta'][2]*.5,atol=0,rtol=0)
        self.assertFalse(np.allclose(sample['prob'][1],(sample['prob'][0]+sample['prob'][2])*.5,atol=1e-12,rtol=0))
        self.assertTrue(all(max(values.values())<=1e-10 for values in checks.values()))
        bad=copy.deepcopy(query); bad['point_id'][0]=99
        with self.assertRaisesRegex(ValueError,'point ID'): M.query_gate(bad,len(bad['point_id']))

    def test_04_twelve_predictions_no_fit_no_labels_and_frozen_input(self):
        _,states,head=self.dev(); cache=self.cache(); op=MockOps(); torch=MockTorch(); before=M.fingerprint(M.rng_capture(torch,False)); backend=M.backend_capture(torch)
        data=dict(states=states,head=head,cache=cache,cache_root=self.fx.cache)
        with mock.patch.object(M,'CHUNK',7),mock.patch.object(op,'fit_one',side_effect=AssertionError('no fitting')), \
             mock.patch.object(torch,'set_num_interop_threads',side_effect=AssertionError('interop changed')):
            with M.runtime_scope(torch,self.terminal,device='cpu'): records=M.predict_scenes(data,self.terminal,op,torch,device='cpu')
        self.assertEqual(len(records),12); self.assertEqual(M.fingerprint(M.rng_capture(torch,False)),before); self.assertEqual(M.backend_capture(torch),backend)
        for item in records:
            with np.load(self.out/item['path'],allow_pickle=False) as f:
                self.assertEqual(set(f.files),{'scene','point_id','pred','branches'}); self.assertEqual(f['pred'].dtype,np.uint8)
                self.assertEqual(f['pred'].shape,(5,item['n_points'])); np.testing.assert_array_equal(f['point_id'],np.arange(item['n_points']))
            self.assertTrue((self.out/('sample_'+item['scene']+'.npz')).exists())
        self.assertGreater(op.predict_calls,0); self.assertEqual(len(self.terminal.cost['scenes']),12)
        self.assertEqual(states[42]['A'][0,0],42e-5)

    def test_05_mutation_and_query_sha_tamper_fail(self):
        _,states,head=self.dev(); cache=self.cache(); data=dict(states=states,head=head,cache=cache,cache_root=self.fx.cache)
        path=self.fx.cache/'scenes'/cache['scenes'][0]['scene']/'query.npz'; path.write_bytes(b'tamper')
        with self.assertRaisesRegex(ValueError,'query SHA'): M.predict_scenes(data,self.terminal,MockOps(),MockTorch(),device='cpu')
        q=dict(point_id=np.arange(2,dtype=np.int64),coord=np.zeros((2,3),np.float32),feat=np.zeros((2,256),np.float32),prob=np.zeros((2,57),np.float32))
        with self.assertRaisesRegex(ValueError,'p0'): M.query_gate(q,2)

    def test_06_snapshot_before_terminal_and_secondary_cleanup(self):
        out=self.root/'sealed'; out.mkdir(); terminal=M.Terminal(out); rows=[]
        for item in self.fx.plan['scenes']:
            name='predictions_'+item['scene']+'.npz'; terminal.put(name,dict(scene=np.asarray(item['scene']),point_id=np.arange(1,dtype=np.int64),
                pred=np.zeros((5,1),np.uint8),branches=np.asarray(M.BRANCHES)),True)
            rows.append(dict(scene=item['scene'],n_points=1,path=name,sha256=M.sha(out/name)))
        M.write(out/'prediction_seal.json',dict(schema_version=1,status='sealed',branches=list(M.BRANCHES),query_labels_read=False,
            inputs=dict(scene_plan='a'*64,dev_predictions='b'*64,cache='c'*64),files={r['path']:r['sha256'] for r in rows},scene_predictions=rows))
        self.assertTrue(terminal.finish(dict(fit_count=0,pretrained_fit_count=2,scene_count=12)))
        record=json.loads((out/'summary.json').read_text()); self.assertFalse(record['query_labels_read']); self.assertFalse(record['evaluation_performed']); self.assertEqual(record['fit_count'],0)
        (out/rows[0]['path']).write_bytes(b'tamper')
        with self.assertRaisesRegex(ValueError,'changed'): M.verify_output(out)
        torch=MockTorch(); initial=M.fingerprint(M.rng_capture(torch,False)); original=self.terminal.put; primary=None
        def broken(name,*args,**kwargs):
            if name=='restoration.json': raise OSError('secondary fixture')
            return original(name,*args,**kwargs)
        try:
            with mock.patch.object(self.terminal,'put',side_effect=broken):
                with M.runtime_scope(torch,self.terminal,device='cpu'):
                    random.random(); np.random.random(); torch.generator.random(); raise RuntimeError('primary fixture')
        except RuntimeError as error: primary=error
        self.assertEqual(M.fingerprint(M.rng_capture(torch,False)),initial); self.assertFalse(self.terminal.finish({},primary))
        error=json.loads((self.out/'summary.json').read_text()); self.assertIn('primary fixture',error['primary_error']['traceback'])
        self.assertTrue(any('secondary fixture' in s for s in error['secondary_errors']))


if __name__=='__main__': unittest.main()
