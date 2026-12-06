#!/usr/bin/env python3
"""Eight bounded pure-CPU N21 worker mocks; no real torch, model or labels."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

SPEC=importlib.util.spec_from_file_location('n21_smoke_under_test',Path(__file__).with_name('smoke.py'))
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


def mock_state(feat,branch,seed):
    q=feat.astype(np.float64); mu=q.mean(0); scale=np.asarray(np.sqrt(np.mean((q-mu)**2)))
    u,r=np.linalg.qr(np.random.Generator(np.random.PCG64(seed)).normal(size=(256,16))); u*=np.where(np.diag(r)<0,-1.,1.)
    return dict(A=np.zeros((16,256)),mu=mu,s=scale,U=u,P=np.eye(256),head_order=np.arange(57,dtype=np.int64),branch=branch,seed=seed)


class MockBase:
    def prepare_head(self,raw,device='cpu',class_order=None):
        return dict(B=np.zeros((12,256)),order=np.arange(57,dtype=np.int64) if class_order is None else np.asarray(class_order).copy())
    def predict(self,feat,p0,state,head):
        return dict(prob=p0.copy(),delta=np.zeros_like(feat,dtype=np.float64),base_logit_drift_max=0.,zero_anchor_exact=True)


class MockOps:
    def __init__(self,torch): self.torch,self.calls,self.prepares=torch,[],0
    def prepare_triplets(self,feat,labels,rooms,rows):
        self.prepares+=1; x=feat.astype(np.float64); order=np.argsort(rows,kind='stable'); norms=np.linalg.norm(x,axis=1)
        room_count=np.asarray([len(np.unique(rooms[labels==c])) for c in range(57)],np.int64); eligible=np.flatnonzero(room_count>=2)
        anchor=order[np.isin(labels[order],eligible)]; shuffled=np.empty_like(labels)
        shuffled[order]=np.random.Generator(np.random.PCG64(20261107)).permutation(labels[order]); weight=np.zeros(len(rows))
        for c in eligible:
            for room in np.unique(rooms[labels==c]):
                local=(labels==c)&(rooms==room); weight[local]=1./(len(eligible)*room_count[c]*local.sum())
        unit=x/norms[:,None]; candidates=unit[order]; distance=np.square(unit[anchor]).sum(1)[:,None]+np.square(candidates).sum(1)[None]-2*(unit[anchor]@candidates.T)
        np.maximum(distance,0.,out=distance)
        result=dict(anchor_index=anchor,anchor_row=rows[anchor],metric_weight=weight[anchor],eligible_classes=eligible,
            excluded_classes=np.flatnonzero(room_count<2),class_room_count=room_count,anchor_count_by_class=np.bincount(labels[anchor],minlength=57),
            label=labels.copy(),room=rooms.copy(),row=rows.copy(),shuffled_label=shuffled,feature_sha256=np.asarray(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()))
        for branch in M.BRANCHES[1:]:
            used=shuffled if branch=='triplet_rowshuffle' else labels
            allowed=anchor[:,None]!=order[None,:]
            if branch!='triplet_allroom': allowed &= rooms[anchor,None]!=rooms[None,order]
            same=used[anchor,None]==used[None,order]
            result[branch+'_anchor_index']=anchor.copy(); result[branch+'_anchor_row']=rows[anchor].copy()
            for name,mask in (('positive',allowed&same),('negative',allowed&~same)):
                if not np.all(mask.any(1)): raise ValueError('synthetic anchor lacks candidate')
                chosen=order[np.where(mask,distance,np.inf).argmin(1)]; result[branch+'_'+name+'_index']=chosen; result[branch+'_'+name+'_row']=rows[chosen]
        return result
    def fit_one(self,feat,p0,labels,rooms,rows,head,branch,seed,base_ops,triplets=None,device='cpu'):
        self.calls.append((branch,seed,(random.random(),float(np.random.random()),self.torch.generator.random()),id(triplets)))
        state=mock_state(feat,branch,seed); trace=[dict(step=i,ce=1.,reg=0.,kl=0.,triplet=0.,loss=1.,grad_norm=0.) for i in range(201)]
        return dict(state=state,scaler=dict(mu=state['mu'],s=state['s']),featuremap=dict(U=state['U']),trace=trace,diagnostics=dict(updates=200))
    def predict(self,feat,p0,state,head,base_ops): return base_ops.predict(feat,p0,state,head)


def fixture(root):
    scene=np.asarray(['scene0001_00']*228+['scene0002_00']*228+['scene0003_00']*228+['scene0000_00']*16)
    y=np.r_[np.tile(np.repeat(np.arange(57),4),3),np.full(16,-999)].astype(np.int64); n=len(y)
    rng=np.random.Generator(np.random.PCG64(5)); p0=np.full((n,57),1./57,np.float32); p0[-16:,-1]=0.; p0[-16:,0]+=np.float32(1./57)
    source=dict(row_index=np.arange(n,dtype=np.int64),scene=scene,point_id=np.arange(n,dtype=np.int64),coord=rng.normal(size=(n,3)).astype(np.float32),
        feat=rng.normal(size=(n,256)).astype(np.float32),prob=p0)
    paths={k:root/v for k,v in dict(source_cache='source.npz',bank='bank.npz',bank_manifest='manifest.json',head_state='head.npz',operators='ops.txt',
        reference_operators='reference.txt',protocol='protocol.txt',reference_state_42='ref42.npz',reference_state_43='ref43.npz').items()}
    np.savez(paths['source_cache'],**source); np.savez_compressed(paths['bank'],**{k:source[k] for k in ('scene','point_id','coord','feat')},label=y,patch=np.asarray([{}],dtype=object))
    head=dict(base_proto=np.ones((12,256),np.float32),novel_proto=np.ones((45,256),np.float32))
    for prefix in ('classifier','classifier_n'):
        for i,shape in ((0,(256,256)),(2,(256,256)),(4,(1,256))): head[prefix+'.%d.weight'%i]=np.zeros(shape,np.float32)
    np.savez(paths['head_state'],**head)
    meta=dict(control_memory_sha256=M.sha(paths['bank']),control_nodes=n,num_classes=57,num_base=12,allowed_labels_by_scene={str(s):list(range(57)) for s in np.unique(scene)})
    paths['bank_manifest'].write_text(json.dumps(meta),encoding='utf-8')
    for key in ('operators','reference_operators','protocol'): paths[key].write_text('synthetic inert asset '+key,encoding='utf-8')
    for seed in (42,43): M.write(paths['reference_state_'+str(seed)],M.pack_tree(dict(state=mock_state(source['feat'][:-16],'unconstrained',seed))),arrays=True)
    args=SimpleNamespace(**{k:str(v) for k,v in paths.items()},operators_sha256=M.sha(paths['operators']),reference_operators_sha256=M.sha(paths['reference_operators']),
        protocol_sha256=M.sha(paths['protocol']),worker_sha256=M.sha(M.__file__),reference_state_42_sha256=M.sha(paths['reference_state_42']),reference_state_43_sha256=M.sha(paths['reference_state_43']))
    return args,source,y,meta


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name); self.args,self.source,self.y,self.meta=fixture(self.root)
        self.out=self.root/'out'; self.out.mkdir(); self.terminal=M.Terminal(self.out)
        self.patch=mock.patch.multiple(M,ROWS=len(self.y),SCANS=4,ROOMS=4,SOURCE_SHA=M.sha(self.args.source_cache),BANK_SHA=M.sha(self.args.bank),
            MANIFEST_SHA=M.sha(self.args.bank_manifest),HEAD_SHA=M.sha(self.args.head_state),REFERENCE_SHA=M.sha(self.args.reference_operators))
        self.patch.start()
    def tearDown(self): self.patch.stop(); self.tmp.cleanup()

    def test_01_identity_room_split_and_source_bytes_unchanged(self):
        split=M.split_for(self.source); self.assertEqual(str(split['held_room']),'scene0000'); self.assertEqual(len(split['held_row']),16)
        bank={k:self.source[k].copy() for k in ('scene','point_id','coord','feat')}; before=self.source['prob'].tobytes(); M.source_gate(self.source,bank,self.meta)
        self.assertEqual(before,self.source['prob'].tobytes()); bank['feat'][0,0]=np.nextafter(bank['feat'][0,0],np.float32(np.inf))
        with self.assertRaisesRegex(ValueError,'byte identity'): M.source_gate(self.source,bank,self.meta)

    def test_02_split_seal_before_only_train_label_interpretation(self):
        reader=M.labels_at; masks=[]; getitem=np.lib.npyio.NpzFile.__getitem__; members=[]
        def checked(path,mask):
            self.assertTrue((self.out/'split_seal.json').exists()); self.assertFalse(mask[-16:].any()); masks.append(mask.copy()); return reader(path,mask)
        def checked_get(archive,key):
            if Path(archive.zip.filename).resolve()==Path(self.args.bank).resolve(): members.append(key); self.assertNotIn(key,('label','patch'))
            return getitem(archive,key)
        with mock.patch.object(M,'labels_at',side_effect=checked),mock.patch.object(np.lib.npyio.NpzFile,'__getitem__',checked_get): data=M.prepare(self.args,self.terminal)
        self.assertEqual(len(masks),1); self.assertEqual(set(members),{'scene','point_id','coord','feat'}); self.assertNotIn('held_label',data['training'])
        with self.assertRaisesRegex(ValueError,'range'): reader(self.args.bank,np.ones(len(self.y),bool))

    def test_03_fixed_triplet_relations_nearest_rows_weights_and_tamper(self):
        data=M.prepare(self.args,self.terminal); t=data['training']; q=self.source['feat'][t['row']]; op=MockOps(MockTorch())
        triplets=op.prepare_triplets(q,t['label'],t['room'],t['row']); M.triplet_gate(triplets,t,q)
        self.assertAlmostEqual(triplets['metric_weight'].sum(),1.); self.assertEqual(len(triplets['eligible_classes']),57)
        bad=copy.deepcopy(triplets); bad['triplet_crossroom_positive_index'][0]=bad['anchor_index'][0]
        with self.assertRaises(ValueError): M.triplet_gate(bad,t,q)
        bad=copy.deepcopy(triplets); bad['metric_weight'][0]+=.01
        with self.assertRaisesRegex(ValueError,'weight'): M.triplet_gate(bad,t,q)
        zero=q.copy(); zero[0]=0.
        with self.assertRaisesRegex(ValueError,'norm'): M.triplet_gate(triplets,t,zero)

    def test_04_training_authorization_allclasses_and_zero_target(self):
        split=M.split_for(self.source); labels=self.y[split['train_mask']]; training=M.train_gate(self.source,split,labels,self.meta)
        self.assertAlmostEqual(training['metric_weight'].sum(),1.)
        bad=copy.deepcopy(self.meta); bad['allowed_labels_by_scene']['scene0001_00']=[]
        with self.assertRaisesRegex(ValueError,'unauthorized'): M.train_gate(self.source,split,labels,bad)
        with self.assertRaisesRegex(ValueError,'all57'): M.train_gate(self.source,split,np.zeros_like(labels),self.meta)
        source=copy.deepcopy(self.source); source['prob'][0,0]=0.
        with self.assertRaisesRegex(ValueError,'p0=0'): M.train_gate(source,split,labels,self.meta)

    def test_05_no_pickle_full_state_and_reference_zero_anchor(self):
        state=mock_state(self.source['feat'][:-16],'ce_only',42); self.terminal.put('state.npz',M.pack_tree(dict(state=state)),True)
        restored=M.unpack_tree(M.load_npz(self.out/'state.npz'))['state']; self.assertEqual(M.fingerprint(state),M.fingerprint(restored))
        with self.assertRaises(FileExistsError): self.terminal.put('state.npz',M.pack_tree(dict(state=state)),True)
        base=MockBase(); op=MockOps(MockTorch()); head=base.prepare_head({}); p=self.source['prob'][-16:]
        prob,_=M.predict_gate(op,self.source['feat'][-16:],p,state,head,base); self.assertEqual(prob.dtype,p.dtype); self.assertEqual(prob.tobytes(),p.tobytes())
        with self.assertRaisesRegex(ValueError,'object'): M.pack_tree(dict(bad=np.asarray([{}],dtype=object)))

    def test_06_eight_mock_fits_shared_triplets_rng_CEreference_and_structural(self):
        data=M.prepare(self.args,self.terminal); torch=MockTorch(); base=MockBase(); op=MockOps(torch)
        initial=M.fingerprint(M.rng_capture(torch,False)); backend=M.backend_capture(torch)
        with mock.patch.object(M,'labels_at',side_effect=AssertionError('fit read labels')),mock.patch.object(torch,'set_num_interop_threads',side_effect=AssertionError('interop mutated')):
            with M.runtime_scope(torch,self.terminal,device='cpu'): records=M.run_fits(data,self.terminal,op,base,torch,device='cpu')
        self.assertEqual(len(records),8); self.assertEqual(op.prepares,1); self.assertEqual(len({v[3] for v in op.calls}),1)
        for group in (op.calls[:4],op.calls[4:]): self.assertEqual(len({v[2] for v in group}),1)
        self.assertEqual(M.fingerprint(M.rng_capture(torch,False)),initial); self.assertEqual(M.backend_capture(torch),backend)
        for seed in (42,43):
            gate=json.loads((self.out/('gates_%d_ce_only.json'%seed)).read_text()); self.assertEqual(gate['CE_reference']['probability'],0.)
            main=json.loads((self.out/('gates_%d_triplet_crossroom.json'%seed)).read_text()); self.assertTrue(main['structural']['passed'])
            state=M.unpack_tree(M.load_npz(self.out/('state_%d_triplet_crossroom.npz'%seed))); self.assertEqual(len(state['trace']),201)
        self.assertEqual(len(self.terminal.cost['arms']),8)

    def test_07_engineering_terminal_requires_snapshot_and_tamper_fails(self):
        self.assertFalse(self.terminal.finish(dict(fit_count=8,decision='engineering_only')))
        out=self.root/'sealed'; out.mkdir(); terminal=M.Terminal(out); terminal.put('pred.json',dict(eight=True))
        M.write(out/'snapshot_seal.json',dict(status='sealed',fit_count=8,held_labels_interpreted=False,files={'pred.json':M.sha(out/'pred.json')}))
        self.assertTrue(terminal.finish(dict(fit_count=8,decision='engineering_only')))
        record=json.loads((out/'summary.json').read_text()); self.assertFalse(record['held_evaluation']); self.assertFalse(record['automatic_next_stage'])
        self.assertEqual(record['decision'],'engineering_only'); (out/'pred.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'changed'): M.verify_seal(out)

    def test_08_primary_secondary_failure_RNG_backend_and_timer(self):
        torch=MockTorch(); initial=M.fingerprint(M.rng_capture(torch,False)); backend=M.backend_capture(torch); original=self.terminal.put; primary=None
        def broken(name,*args,**kwargs):
            if name=='restoration.json': raise OSError('secondary restoration fixture')
            return original(name,*args,**kwargs)
        try:
            with mock.patch.object(self.terminal,'put',side_effect=broken):
                with M.runtime_scope(torch,self.terminal,device='cpu'):
                    random.random(); np.random.random(); torch.generator.random(); raise RuntimeError('primary fit fixture')
        except RuntimeError as problem: primary=problem
        self.assertEqual(M.fingerprint(M.rng_capture(torch,False)),initial); self.assertEqual(M.backend_capture(torch),backend)
        self.assertFalse(self.terminal.finish({},primary)); record=json.loads((self.out/'run.json').read_text())
        self.assertIn('primary fit fixture',record['primary_error']['traceback']); self.assertTrue(any('secondary restoration fixture' in s for s in record['secondary_errors']))
        terminal=M.Terminal(self.root); calls=[]; terminal.expire(lambda:calls.append(True)); self.assertEqual(calls,[True])
        with self.assertRaises(TimeoutError): terminal.check()


if __name__=='__main__': unittest.main()
