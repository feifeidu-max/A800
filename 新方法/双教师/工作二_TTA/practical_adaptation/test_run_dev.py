#!/usr/bin/env python3
"""Eight bounded CPU mock tests; no real bank, development query, labels or GPU."""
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

SPEC=importlib.util.spec_from_file_location('practical_dev_under_test',Path(__file__).with_name('run_dev.py'))
M=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)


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
        self.generator=random.Random(21); self.threads,self.interop,self.dtype=6,3,'float32'; self.deterministic,self.warn=False,False
        self.backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True,enabled=True,benchmark=True,deterministic=False))
    def get_rng_state(self): return MockTensor(np.asarray(self.generator.getstate()[1],np.uint64))
    def set_rng_state(self,v): self.generator.setstate((3,tuple(map(int,v.numpy())),None))
    def manual_seed(self,seed): self.generator.seed(seed)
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
    def __init__(self): self.calls=[]
    def prepare_head(self,raw,device='cpu'): return {k:v.copy() for k,v in raw.items()}
    def fit_one(self,feat,p0,labels,rooms,head,branch,seed,device='cpu'):
        self.calls.append((seed,branch,len(labels))); q=feat.astype(np.float64); mu=q.mean(0); scale=np.asarray(np.sqrt(np.mean((q-mu)**2)))
        u,r=np.linalg.qr(np.random.Generator(np.random.PCG64(seed)).normal(size=(256,16))); u*=np.where(np.diag(r)<0,-1.,1.)
        state=dict(A=np.full((16,256),seed*1e-5),mu=mu,s=scale,U=u,P=np.eye(256),head_order=np.arange(57,dtype=np.int64),branch=branch,seed=seed)
        trace=[dict(step=i,ce=1.,reg=0.,loss=1.,grad_norm=0.) for i in range(201)]
        return dict(state=state,scaler=dict(mu=mu,s=scale),featuremap=dict(U=u),projection=dict(output_dimension=256),trace=trace,diagnostics=dict(updates=200))
    def predict(self,feat,p0,state,head):
        q=feat.astype(np.float64); delta=np.full_like(q,float(state['A'][0,0])); delta[~np.isfinite(delta)]=np.nan
        if not np.any(state['A']): prob=p0.copy()
        else:
            score=np.arange(57,dtype=np.float64)[None,:]*float(state['A'][0,0]); weight=p0.astype(np.float64)*np.exp(score)
            prob=weight/weight.sum(1,keepdims=True)
        return dict(prob=prob,delta=delta)


def fixture(root):
    n=114; scene=np.asarray(['scene0001_00']*57+['scene0002_00']*57); labels=np.tile(np.arange(57,dtype=np.int64),2)
    generator=np.random.Generator(np.random.PCG64(3)); prob=np.full((n,57),1./57,np.float32)
    source=dict(row_index=np.arange(n,dtype=np.int64),scene=scene,point_id=np.arange(n,dtype=np.int64),coord=generator.normal(size=(n,3)).astype(np.float32),
        feat=generator.normal(size=(n,256)).astype(np.float32),prob=prob)
    paths={k:root/v for k,v in dict(source_cache='source.npz',bank='bank.npz',bank_manifest='manifest.json',head_state='head.npz',
        reference_operators='ops.txt',query_manifest='query_manifest.json',protocol='protocol.txt').items()}
    np.savez(paths['source_cache'],**source); np.savez_compressed(paths['bank'],**{k:source[k] for k in ('scene','point_id','coord','feat')},label=labels,patch=np.asarray([{}],dtype=object))
    np.savez(paths['head_state'],base_proto=np.ones((12,256),np.float32))
    meta=dict(control_memory_sha256=M.sha(paths['bank']),control_nodes=n,num_classes=57,num_base=12,allowed_labels_by_scene={str(s):list(range(57)) for s in scene},
        config_sha256=M.CONFIG_SHA,checkpoint_sha256=M.CHECKPOINT_SHA,feature_io_sha256=M.EXTRACTOR_SHA,model_sha256_before=M.MODEL_SHA,model_sha256_after=M.MODEL_SHA,seed=20261106)
    paths['bank_manifest'].write_text(json.dumps(meta),encoding='utf-8'); paths['reference_operators'].write_text('mock ops',encoding='utf-8'); paths['protocol'].write_text('mock protocol',encoding='utf-8')
    rootdev=root/'dev'; entries=[]; commits={}; identity_sha='a'*64
    for i,name in enumerate(M.SCENES):
        folder=rootdev/'scenes'/name; folder.mkdir(parents=True); count=17+i
        p0=np.full((count,57),1./56,np.float32); p0[:,-1]=0.
        q=dict(point_id=np.arange(count,dtype=np.int64),coord=generator.normal(size=(count,3)).astype(np.float32),
            feat=generator.normal(size=(count,256)).astype(np.float32),prob=p0)
        np.savez(folder/'query.npz',**q)
        record=dict(status='committed',scene=name,physical_room=name[:9],identity_sha256=identity_sha,n_points=count,
            files={'query.npz':M.sha(folder/'query.npz')},evaluator_files={'evaluator/targets_'+name+'.npz':'b'*64})
        (folder/'commit.json').write_text(json.dumps(record),encoding='utf-8'); commits[name]=M.sha(folder/'commit.json')
        entries.append(dict(scene=name,n_points=count,query_path=str(folder/'query.npz'),query_sha256=M.sha(folder/'query.npz'),
            commit_path=str(folder/'commit.json'),commit_sha256=commits[name],target_path=str(rootdev/'evaluator'/('targets_'+name+'.npz')),target_sha256='b'*64))
    identity=dict(partition='development',split='train',seed=20261106,scenes=[dict(scene=s) for s in M.SCENES],model_sha256=M.MODEL_SHA,
        bank_manifest_sha256=M.sha(paths['bank_manifest']),source_sha256={'feature_io.py':M.EXTRACTOR_SHA},
        resource_sha256={'config':M.CONFIG_SHA,'checkpoint':M.CHECKPOINT_SHA,'registration':M.REGISTRATION_SHA,'bank':M.sha(paths['bank'])})
    run=dict(status='completed',identity=identity,identity_sha256=identity_sha,scene_commit_sha256=commits,model_sha256_before=M.MODEL_SHA,model_sha256_after=M.MODEL_SHA)
    (rootdev/'run.json').write_text(json.dumps(run),encoding='utf-8'); devsha=M.sha(rootdev/'run.json')
    manifest=dict(schema_version=1,partition='development',split='train',num_classes=57,num_base=12,source_seed=20261106,dev_root=str(rootdev),
        dev_run_sha256=devsha,dev_identity_sha256=identity_sha,source_model_sha256=M.MODEL_SHA,scenes=entries)
    paths['query_manifest'].write_text(json.dumps(manifest),encoding='utf-8')
    args=SimpleNamespace(**{k:str(v) for k,v in paths.items()},reference_operators_sha256=M.sha(paths['reference_operators']),dev_root=str(rootdev),
        dev_run_sha256=devsha,query_manifest_sha256=M.sha(paths['query_manifest']),protocol_sha256=M.sha(paths['protocol']),worker_sha256=M.sha(M.__file__))
    return args,source,labels,meta,manifest,run


class DevTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name); self.args,self.source,self.labels,self.meta,self.manifest,self.run=fixture(self.root)
        self.out=self.root/'out'; self.out.mkdir(); self.terminal=M.Terminal(self.out)
        self.patch=mock.patch.multiple(M,ROWS=114,SCANS=2,ROOMS=2,SOURCE_SHA=M.sha(self.args.source_cache),BANK_SHA=M.sha(self.args.bank),
            MANIFEST_SHA=M.sha(self.args.bank_manifest),HEAD_SHA=M.sha(self.args.head_state),HEAD_BYTES=Path(self.args.head_state).stat().st_size,
            OPS_SHA=self.args.reference_operators_sha256,DEV_SHA=self.args.dev_run_sha256)
        self.patch.start()
    def tearDown(self): self.patch.stop(); self.tmp.cleanup()

    def training(self): return M.support_labels(self.source,self.labels,self.meta)
    def data(self): return dict(source=self.source,head_arrays={'base_proto':np.ones((12,256),np.float32)},training=self.training(),entries=self.manifest['scenes'],run=self.run)

    def test_01_support_identity_authorization_and_weight(self):
        reader=M.labels_at; calls=[]; getitem=np.lib.npyio.NpzFile.__getitem__; members=[]
        def checked(path): calls.append(str(path)); return reader(path)
        def checked_get(archive,key):
            if Path(archive.zip.filename).resolve()==Path(self.args.bank).resolve():
                members.append(key); self.assertNotIn(key,('label','patch'))
            return getitem(archive,key)
        with mock.patch.object(M,'labels_at',side_effect=checked),mock.patch.object(np.lib.npyio.NpzFile,'__getitem__',checked_get):
            data=M.prepare(self.args,self.terminal)
        self.assertEqual(len(calls),1); self.assertEqual(set(members),{'scene','point_id','coord','feat'})
        np.testing.assert_array_equal(data['training']['label'],self.labels)
        bank={k:self.source[k].copy() for k in ('scene','point_id','coord','feat')}; M.source_gate(self.source,bank,self.meta)
        train=self.training(); self.assertAlmostEqual(train['weight'].sum(),1.)
        np.testing.assert_allclose(np.bincount(self.labels,weights=train['weight']),1./57,atol=1e-14)
        bank['coord'][0,0]=np.nextafter(bank['coord'][0,0],np.float32(np.inf))
        with self.assertRaisesRegex(ValueError,'identity'): M.source_gate(self.source,bank,self.meta)
        bad=copy.deepcopy(self.meta); bad['allowed_labels_by_scene']['scene0001_00']=[]
        with self.assertRaisesRegex(ValueError,'unauthorized'): M.support_labels(self.source,self.labels,bad)

    def test_02_recipe_manifest_commit_and_no_target_access(self):
        entries=M.recipe_gate(self.run,self.manifest,Path(self.args.dev_root)); self.assertEqual(len(entries),7)
        q=M.read_scene(entries[0],self.run,self.terminal); self.assertEqual(len(q['point_id']),17)
        self.assertFalse(Path(entries[0]['target_path']).exists()); self.assertEqual(set(q),{'point_id','coord','feat','prob'})
        bad=copy.deepcopy(self.manifest); bad['scenes'][0]['commit_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'digests'): M.recipe_gate(self.run,bad,Path(self.args.dev_root))
        bad=copy.deepcopy(self.run); bad['identity']['seed']=99
        with self.assertRaisesRegex(ValueError,'recipe'): M.recipe_gate(bad,self.manifest,Path(self.args.dev_root))
        bad=copy.deepcopy(entries[0]); bad['query_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'identity'): M.read_scene(bad,self.run,self.terminal)

    def test_03_query_identity_nonfinite_and_probability_checks(self):
        q=M.read_scene(self.manifest['scenes'][0],self.run,self.terminal); bad=copy.deepcopy(q); bad['point_id'][0]=1
        with self.assertRaisesRegex(ValueError,'point_id'): M.query_gate(bad,17)
        bad=copy.deepcopy(q); bad['coord'][0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'coord'): M.query_gate(bad,17)
        bad=copy.deepcopy(q); bad['prob'][0]=0
        with self.assertRaisesRegex(ValueError,'p0'): M.query_gate(bad,17)
        bad=copy.deepcopy(q); bad['target']=np.zeros(17)
        with self.assertRaisesRegex(ValueError,'query only'): M.query_gate(bad,17)

    def test_04_half_scales_A_not_prob_and_zero_anchor(self):
        data=self.data(); torch=MockTorch(); op=MockOps(); head,states=M.fit_states(data,self.terminal,op,torch,device='cpu')
        self.assertEqual(op.calls,[(42,'unconstrained',114),(43,'unconstrained',114)])
        q=M.read_scene(self.manifest['scenes'][0],self.run,self.terminal); sample,checks=M.sample_gate(op,q,head,states)
        self.assertEqual(sample['source_prob'].dtype,np.float32); self.assertEqual(sample['prob'].shape,(5,16,57))
        np.testing.assert_allclose(sample['delta'][1],sample['delta'][2]*.5,atol=0,rtol=0)
        np.testing.assert_allclose(sample['delta'][3],sample['delta'][4]*.5,atol=0,rtol=0)
        self.assertFalse(np.allclose(sample['prob'][1],(sample['prob'][0]+sample['prob'][2])*.5,atol=1e-12,rtol=0))
        self.assertTrue(all(max(v.values())<=1e-10 for v in checks.values()))

    def test_05_all_seven_prediction_schema_chunk_and_no_GT(self):
        data=self.data(); torch=MockTorch(); op=MockOps(); head,states=M.fit_states(data,self.terminal,op,torch,device='cpu')
        with mock.patch.object(M,'CHUNK',7),mock.patch.object(M,'labels_at',side_effect=AssertionError('query read labels')):
            records=M.predict_scenes(data,self.terminal,op,torch,head,states,device='cpu')
        self.assertEqual([r['scene'] for r in records],list(M.SCENES))
        for item in records:
            with np.load(self.out/item['path'],allow_pickle=False) as f:
                self.assertEqual(set(f.files),{'scene','point_id','pred','branches'}); self.assertEqual(f['pred'].dtype,np.uint8)
                self.assertEqual(f['pred'].shape,(5,item['n_points'])); np.testing.assert_array_equal(f['point_id'],np.arange(item['n_points']))
            self.assertTrue((self.out/('sample_'+item['scene']+'.npz')).exists())
        self.assertEqual(len(op.calls),2)

    def test_06_state_roundtrip_and_head_state_mutation_fails(self):
        data=self.data(); torch=MockTorch(); op=MockOps(); head,states=M.fit_states(data,self.terminal,op,torch,device='cpu')
        decoded=M.unpack_tree(M.load_npz(self.out/'state_42_full.npz')); self.assertEqual(M.fingerprint(states[42]),M.fingerprint(decoded['state']))
        original=op.predict
        def bad(feat,p0,state,head): head['base_proto'][0,0]+=1; return original(feat,p0,state,head)
        with mock.patch.object(op,'predict',side_effect=bad):
            with self.assertRaisesRegex(ValueError,'mutated'): M.predict_scenes(data,self.terminal,op,torch,head,states,device='cpu')
        with self.assertRaisesRegex(ValueError,'object'): M.pack_tree(dict(bad=np.asarray([{}],dtype=object)))

    def test_07_seal_before_completed_and_tamper_fails(self):
        out=self.root/'sealed'; out.mkdir(); terminal=M.Terminal(out); records=[]
        for scene in M.SCENES:
            name='predictions_'+scene+'.npz'; terminal.put(name,dict(scene=np.asarray(scene),point_id=np.arange(1,dtype=np.int64),pred=np.zeros((5,1),np.uint8),branches=np.asarray(M.BRANCHES)),True)
            records.append(dict(scene=scene,n_points=1,path=name,sha256=M.sha(out/name)))
        files={r['path']:r['sha256'] for r in records}; M.write(out/'prediction_seal.json',dict(schema_version=1,status='sealed',branches=list(M.BRANCHES),
            inputs={'query_manifest':'a'*64},files=files,scene_predictions=records,query_labels_read=False))
        self.assertTrue(terminal.finish(dict(fit_count=2,scene_count=7))); record=json.loads((out/'summary.json').read_text())
        self.assertFalse(record['query_labels_read']); self.assertFalse(record['evaluation_performed']); self.assertFalse(record['novel_HM_reported'])
        (out/records[0]['path']).write_bytes(b'tamper')
        with self.assertRaisesRegex(ValueError,'changed'): M.verify_seal(out)
        self.assertFalse(self.terminal.finish(dict(fit_count=2,scene_count=7)))

    def test_08_rng_backend_restoration_primary_secondary_and_timer(self):
        torch=MockTorch(); initial=M.fingerprint(M.rng_capture(torch,False)); backend=M.backend_capture(torch); original=self.terminal.put; primary=None
        def broken(name,*args,**kwargs):
            if name=='restoration.json': raise OSError('secondary restoration fixture')
            return original(name,*args,**kwargs)
        try:
            with mock.patch.object(self.terminal,'put',side_effect=broken),mock.patch.object(torch,'set_num_interop_threads',side_effect=AssertionError('interop mutated')):
                with M.runtime_scope(torch,self.terminal,device='cpu'):
                    random.random(); np.random.random(); torch.generator.random(); raise RuntimeError('primary fixture')
        except RuntimeError as problem: primary=problem
        self.assertEqual(M.fingerprint(M.rng_capture(torch,False)),initial); self.assertEqual(M.backend_capture(torch),backend)
        self.assertFalse(self.terminal.finish({},primary)); record=json.loads((self.out/'run.json').read_text())
        self.assertIn('primary fixture',record['primary_error']['traceback']); self.assertTrue(any('secondary restoration fixture' in s for s in record['secondary_errors']))
        terminal=M.Terminal(self.root); calls=[]; terminal.expire(lambda:calls.append(True)); self.assertEqual(calls,[True])
        with self.assertRaises(TimeoutError): terminal.check()


if __name__=='__main__': unittest.main()
