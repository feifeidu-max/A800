#!/usr/bin/env python3
"""15 synthetic CPU fixtures; no Torch/TabICL, real assets, or GPU."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
SPEC=importlib.util.spec_from_file_location('n12_v2_tested',Path(__file__).with_name('smoke.py'))
M=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)


def tensor(name,value,kind):
    return dict(name=name,kind=kind,is_none=value is None,dtype=None if value is None else 'torch.float32',shape=None if value is None else list(value.shape),device=None if value is None else 'cuda:0',requires_grad=None if value is None else False,sha256=None if value is None else hashlib.sha256(value.tobytes()).hexdigest())

def state(materialized=False):
    key='row_interactor.tf_row.rope'; weight=tensor('weight',np.array([1.],np.float32),'parameter')
    return dict(parameters={'weight':weight},persistent={'weight':dict(weight,kind='persistent')},
                nonpersistent={M.CACHE:tensor(M.CACHE,np.ones((260,16),np.float32) if materialized else None,'nonpersistent'),key+'.cached_scales':tensor(key+'.cached_scales',None,'nonpersistent'),key+'.dummy':tensor(key+'.dummy',np.array(0,np.float32),'nonpersistent'),key+'.scale':tensor(key+'.scale',None,'nonpersistent')},
                rope_config=dict(module='tabicl.model.rope',type='RotaryEmbedding',cache_if_possible=True,learned_freq=False,freqs_for='lang',use_xpos=False,interpolate_factor=1.),
                cache_validation=dict(valid=True,materialized=materialized,matched_position_dtype=['torch.float16'] if materialized else [],sequence_length=260))


class Classifier:
    def __init__(self,mode='ok'):
        self.__dict__.update(M.API); self.mode=mode; self.calls=[]; self.state=state(); self.fit_count=0
        self.inference_config_=SimpleNamespace(**{name:SimpleNamespace(**M.MEMORY) for name in M.MANAGERS})
    def fit(self,x,y):
        self.fit_count+=1; self.context=x.copy(); self.labels=y.copy(); self.classes_=np.unique(y)
        if self.mode=='fit_fail': raise MemoryError('synthetic fit OOM')
        if self.mode=='bad_classes': self.classes_=self.classes_[::-1]
        if self.mode=='bad_manager': self.inference_config_.COL_CONFIG.min_batch_size=1
        return self
    def predict_proba(self,x):
        self.calls.append(x.copy())
        if self.mode=='predict_fail': raise MemoryError('synthetic predict OOM')
        self.state=state(True); z=x[:,:57].astype(np.float64); z-=z.max(1,keepdims=True); p=np.exp(z); p/=p.sum(1,keepdims=True)
        if self.mode=='parity' and len(self.calls)>1: p=np.roll(p,1,axis=1)
        if self.mode in ('state','double'): self.state['persistent']['weight']['sha256']='changed'
        if self.mode=='nan': p[0,0]=np.nan
        return p


class MockRuntime:
    def __init__(self,mode='ok'): self.clf=Classifier(mode); self.restored=False
    @contextlib.contextmanager
    def scope(self,out,faults=None):
        faults=faults or M.Faults(); before=(random.getstate(),np.random.get_state())
        try:
            random.seed(42); np.random.seed(42); M.write(out/'runtime.json',dict(mock=True)); yield self
        except Exception as error: faults.capture(error,'runtime_body')
        finally:
            random.setstate(before[0]); np.random.set_state(before[1]); self.restored=True
            faults.attempt('rng_receipt',lambda:M.write(out/'rng_state.json',dict(restored=True,mock=True)))
            if self.clf.mode=='double': faults.capture(RuntimeError('secondary RNG fixture'),'rng_restore')
        faults.raise_primary()
    def create(self,path): return self.clf
    def call(self,f,*args): return f(*args)
    def place_model(self,clf): self.placed=True
    def model_state(self,clf):
        if clf.mode=='double' and clf.calls:
            clf.inspections=getattr(clf,'inspections',0)+1
            if clf.inspections>1: raise RuntimeError('secondary state fixture')
        return copy.deepcopy(clf.state)
    def memory(self): return dict(peak_allocated_bytes=0,peak_reserved_bytes=0)


def fixture(root):
    folder=root/'inputs'; folder.mkdir(); n=117; rng=np.random.default_rng(61107)
    scenes=np.array(['scene0000_00']*60+['scene0001_00']*57); ids=np.r_[np.arange(60),np.arange(57)].astype(np.int64)
    data=dict(row_index=np.arange(n,dtype=np.int64),scene=scenes,point_id=ids,coord=rng.normal(size=(n,3)).astype(np.float32),feat=rng.normal(size=(n,256)).astype(np.float32),prob=np.full((n,57),1/57,np.float32))
    labels=np.r_[np.full(60,-999),np.arange(57)].astype(np.int64)
    source=folder/'source_support.npz'; bank=folder/'control_memory.npz'; manifest=folder/'manifest.json'; model=folder/'model.ckpt'
    np.savez(source,**data); np.savez_compressed(bank,**{k:data[k] for k in ('scene','point_id','coord')},label=labels); model.write_bytes(b'SYNTHETIC')
    M.write(manifest,dict(status='completed',control_memory_sha256=M.sha(bank),allowed_labels_by_scene={s:list(range(57)) for s in np.unique(scenes)}))
    constants=dict(POINTS=n,SCANS=2,ROOMS=2,SOURCE_SHA=M.sha(source),BANK_SHA=M.sha(bank),MANIFEST_SHA=M.sha(manifest),WEIGHTS_SHA=M.sha(model))
    paths=dict(source_support=source,bank=bank,bank_manifest=manifest,model_path=model); argv=[]
    for key,path in paths.items(): argv.extend(['--'+key.replace('_','-'),str(path)])
    return data,labels,paths,constants,argv


class SmokeTests(unittest.TestCase):
    def setUp(self): self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()
    def out(self,name='out'):
        path=self.root/name; path.mkdir(); return path
    def run_main(self,argv,constants,runtime,name='output'):
        out=self.root/name
        with mock.patch.multiple(M,**constants),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()): rc=M.main(argv+['--out-dir',str(out)],runtime_factory=lambda:runtime)
        return rc,out
    def test_01_complete_CLI_and_output_seal(self):
        data,_,_,constants,argv=fixture(self.root); rt=MockRuntime(); writer=M.write; order=[]
        def observe(path,value):
            if path.name in ('summary.json','run.json','progress.json') and value.get('status')=='completed': self.assertTrue((path.parent/'output_seal.json').exists()); order.append(path.name)
            return writer(path,value)
        with mock.patch.object(M,'write',side_effect=observe): rc,out=self.run_main(argv,constants,rt)
        self.assertEqual(rc,0); self.assertEqual(order,['summary.json','run.json','progress.json']); self.assertTrue(rt.restored)
        np.testing.assert_array_equal(rt.clf.context,data['feat'][60:]); np.testing.assert_array_equal(rt.clf.labels,np.arange(57))
        self.assertEqual([len(x) for x in rt.clf.calls],[60,1,7,8,16]); np.testing.assert_array_equal(rt.clf.calls[-1],data['feat'][:16][::-1])
        with np.load(out/'predictions.npz',allow_pickle=False) as z:
            self.assertEqual(set(z.files),{'row_index','scene','point_id','coord','prob','source_prob','classes'}); self.assertEqual(z['prob'].shape,(60,57))
            np.testing.assert_array_equal(z['row_index'],np.arange(60)); np.testing.assert_array_equal(z['source_prob'],data['prob'][:60])
        for name,digest in M.read(out/'output_seal.json')['files'].items(): self.assertEqual(M.sha(out/name),digest)
        cost=M.read(out/'cost.json'); self.assertEqual(len(cost['calls']),6); self.assertAlmostEqual(cost['parity_extra_seconds'],sum(x['seconds'] for x in cost['calls'][2:]))
        self.assertEqual(len(list((out/'calls').glob('*.npz'))),5)
        for name in order:
            r=M.read(out/name); self.assertTrue(r['completed']); self.assertFalse(r['held_labels_read']); self.assertFalse(r['held_scored']); self.assertFalse(r['method_success'])
    def test_02_structural_choice_tie_and_seal_before_labels(self):
        data,_,paths,_,_=fixture(self.root); out=self.out(); reader=M.labels_at; rooms=np.array([s[:9] for s in data['scene']])
        def selected(path,mask):
            self.assertEqual(M.read(out/'split_seal.json')['files']['split.npz'],M.sha(out/'split.npz')); np.testing.assert_array_equal(mask,np.arange(117)>=60); return reader(path,mask)
        with mock.patch.object(M,'labels_at',side_effect=selected): train,q,y,plan=M.split_labels(data,rooms,paths['bank'],M.read(paths['bank_manifest']),out,{})
        self.assertEqual(plan['query_room'],'scene0000'); self.assertEqual(len(train),57); np.testing.assert_array_equal(y,np.arange(57))
        rooms=np.array(['scene0002']*57+['scene0001']*57+['scene0003']*3); d=dict(data,scene=np.array([s+'_00' for s in rooms])); m=dict(allowed_labels_by_scene={s:list(range(57)) for s in np.unique(d['scene'])})
        with mock.patch.object(M,'labels_at',return_value=np.arange(60)%57): _,q,_,p=M.split_labels(d,rooms,paths['bank'],m,self.out('tie'),{})
        self.assertEqual(p['query_room'],'scene0001'); np.testing.assert_array_equal(q,np.arange(57,114))
    def test_03_held_labels_never_interpreted(self):
        _,labels,paths,_,_=fixture(self.root); mask=np.arange(117)>=60
        np.testing.assert_array_equal(M.labels_at(paths['bank'],mask),np.arange(57)); labels[:60]=999999; np.savez_compressed(paths['bank'],label=labels)
        np.testing.assert_array_equal(M.labels_at(paths['bank'],mask),np.arange(57)); labels[60]=-1; np.savez(paths['bank'],label=labels)
        with self.assertRaises(ValueError): M.labels_at(paths['bank'],mask)
    def test_04_authorization_and_missing_class(self):
        d,_,p,_,_=fixture(self.root); rooms=np.array([s[:9] for s in d['scene']]); m=M.read(p['bank_manifest']); m['allowed_labels_by_scene']['scene0001_00']=[0]
        with self.assertRaisesRegex(ValueError,'authorization'): M.split_labels(d,rooms,p['bank'],m,self.out(),{})
        with mock.patch.object(M,'labels_at',return_value=np.zeros(57,np.int64)):
            with self.assertRaisesRegex(ValueError,'57'): M.split_labels(d,rooms,p['bank'],M.read(p['bank_manifest']),self.out('missing'),{})
    def test_05_identity_schema_and_SHA(self):
        d,_,p,c,_=fixture(self.root)
        with mock.patch.multiple(M,**c): np.testing.assert_array_equal(M.load_inputs(p,lambda:None)[0]['feat'],d['feat'])
        np.savez(p['source_support'],**dict(d,row_index=d['row_index'][::-1])); c['SOURCE_SHA']=M.sha(p['source_support'])
        with mock.patch.multiple(M,**c):
            with self.assertRaisesRegex(ValueError,'row mapping'): M.load_inputs(p,lambda:None)
        np.savez(p['source_support'],**d); c['SOURCE_SHA']=M.sha(p['source_support']); p['model_path'].write_bytes(b'changed')
        with mock.patch.multiple(M,**c):
            with self.assertRaisesRegex(ValueError,'SHA'): M.load_inputs(p,lambda:None)
    def test_06_parity_classes_config_and_state_fail(self):
        d,_,p,_,_=fixture(self.root)
        for mode in ('parity','bad_classes','bad_manager','state','nan'):
            rt=MockRuntime(mode)
            with self.assertRaises(ValueError): M.inference(rt,d,np.arange(60,117),np.arange(60),np.arange(57),p['model_path'],self.out(mode),lambda:None)
            self.assertEqual(rt.clf.fit_count,1); self.assertLessEqual(len(rt.clf.calls),5); self.assertTrue((self.root/mode/'cost.json').exists())
    def test_07_OOM_no_retry_retains_cost_peak_rng(self):
        _,_,_,c,a=fixture(self.root)
        for mode,count in (('fit_fail',0),('predict_fail',1)):
            rt=MockRuntime(mode); rc,out=self.run_main(a,c,rt,mode); self.assertEqual(rc,1); self.assertEqual(rt.clf.fit_count,1); self.assertEqual(len(rt.clf.calls),count); self.assertTrue(rt.restored)
            self.assertFalse((out/'output_seal.json').exists()); cost=M.read(out/'cost.json'); self.assertEqual(cost['peak_allocated_bytes'],0); self.assertEqual(cost['calls'][-1]['status'],'failed')
            self.assertIn('OOM',M.read(out/'summary.json')['primary_exception']['message'])
    def test_08_rng_restore_success_and_failure(self):
        before=(random.getstate(),np.random.get_state()); rt=MockRuntime()
        with self.assertRaises(RuntimeError):
            with rt.scope(self.out()): random.random(); np.random.random(); raise RuntimeError('fixture')
        self.assertEqual(random.getstate(),before[0]); after=np.random.get_state(); np.testing.assert_array_equal(after[1],before[1][1]); self.assertEqual(after[2:],before[1][2:])
    def test_09_terminal_independent_writes_late_timer_deadline(self):
        t=M.Terminal(self.out()); writer=M.write; names=[]
        def broken(path,value):
            names.append(path.name)
            if path.name=='summary.json': raise OSError('fixture summary failure')
            writer(path,value)
        with mock.patch.object(M,'write',side_effect=broken),contextlib.redirect_stderr(io.StringIO()): t.fail(RuntimeError('primary fixture'))
        self.assertEqual(names,['summary.json','run.json','progress.json']); self.assertEqual(M.read(t.out/'run.json')['decision'],'stop')
        with mock.patch.object(M.os,'_exit') as exit_process: t.expire(); exit_process.assert_not_called()
        t=M.Terminal(self.out('done')); t.complete({})
        with mock.patch.object(M.os,'_exit') as exit_process: t.expire(); exit_process.assert_not_called()
        t=M.Terminal(self.out('timeout')); t.started-=M.BUDGET+1
        with self.assertRaises(TimeoutError): t.complete({})
        with mock.patch.object(M.os,'_exit') as exit_process: t.expire(); exit_process.assert_called_once_with(124)
    def test_10_input_change_prevents_seal(self):
        _,_,p,c,a=fixture(self.root)
        class Tamper(MockRuntime):
            @contextlib.contextmanager
            def scope(self,out,faults=None):
                with super().scope(out,faults): yield self
                p['model_path'].write_bytes(b'tampered')
        rc,out=self.run_main(a,c,Tamper()); self.assertEqual(rc,1); self.assertFalse((out/'output_seal.json').exists()); self.assertIn('input changed',M.read(out/'summary.json')['error'])
    def test_11_expiry_before_labels_freshout(self):
        d,_,p,_,a=fixture(self.root); rooms=np.array([s[:9] for s in d['scene']])
        def expired(): raise TimeoutError('fixture')
        with mock.patch.object(M,'labels_at') as reader:
            with self.assertRaises(TimeoutError): M.split_labels(d,rooms,p['bank'],M.read(p['bank_manifest']),self.out(),{},expired)
            reader.assert_not_called()
        with self.assertRaises(ValueError): M.main(a+['--out-dir',str(self.out('existing'))],runtime_factory=MockRuntime)
    def test_12_lazy_imports_limits_and_fixed_API(self):
        text=Path(M.__file__).read_text(encoding='utf-8'); ast.parse(text,feature_version=(3,10)); self.assertLessEqual(len(text.splitlines()),360)
        self.assertEqual(M.BUDGET,300); self.assertNotIn('torch',M.__dict__); self.assertNotIn('tabicl',M.__dict__); self.assertNotIn('posterior_head',text)
        self.assertEqual(M.MEMORY['min_batch_size'],50000); self.assertEqual(M.API['random_state'],42); self.assertFalse(M.API['allow_auto_download'])
    def test_13_only_exact_cache_materialization_allowed_then_stable(self):
        initial,current=state(),state(True); result=M.state_diff(initial,current,initial); self.assertTrue(result['passed']); self.assertEqual([x['name'] for x in result['changes']],[M.CACHE])
        self.assertTrue(M.state_diff(initial,current,current)['passed'])
        bad=copy.deepcopy(current); bad['nonpersistent'][M.CACHE]['sha256']='different'; self.assertFalse(M.state_diff(initial,bad,current)['passed'])
        for key in ('row_interactor.tf_row.rope.cached_scales','other.cache'):
            bad=copy.deepcopy(current); bad['nonpersistent'][key]=tensor(key,np.ones(1,np.float32),'nonpersistent'); self.assertFalse(M.state_diff(initial,bad,initial)['passed'])
        bad=copy.deepcopy(current); bad['cache_validation']['valid']=False; self.assertFalse(M.state_diff(initial,bad,initial)['passed'])
    def test_14_parameter_and_persistent_changes_always_rejected(self):
        initial,current=state(),state(True)
        for group in ('parameters','persistent'):
            for change in ('changed','added','removed'):
                bad=copy.deepcopy(current)
                if change=='changed': bad[group]['weight']['sha256']='bad'
                elif change=='added': bad[group]['new']=tensor('new',np.ones(1,np.float32),group)
                else: del bad[group]['weight']
                result=M.state_diff(initial,bad,initial); self.assertFalse(result['passed']); self.assertTrue(any(x['group']==group for x in result['changes']))
    def test_15_saved_p_primary_traceback_and_secondary_state_rng_errors(self):
        _,_,_,c,a=fixture(self.root); rt=MockRuntime('double'); writer=M.write; saved=[]
        def observe(path,value):
            if path.name=='model_state.json' and value.get('checks'):
                p=path.parent/'calls/full_query.npz'; self.assertTrue(p.is_file()); self.assertFalse(p.with_suffix('.npz.tmp').exists()); saved.append(p)
            return writer(path,value)
        with mock.patch.object(M,'write',side_effect=observe): rc,out=self.run_main(a,c,rt)
        self.assertEqual(rc,1); self.assertTrue(saved); self.assertFalse((out/'output_seal.json').exists())
        with np.load(out/'calls/full_query.npz',allow_pickle=False) as z: self.assertEqual(z['prob'].shape,(60,57)); self.assertFalse(z['accepted']); np.testing.assert_array_equal(z['row_index'],np.arange(60))
        for name in ('summary.json','run.json','progress.json'):
            r=M.read(out/name); self.assertEqual(r['primary_exception']['type'],'ValueError'); self.assertIn('state gate',r['error']); self.assertIn('Traceback',r['primary_exception']['traceback'])
            self.assertEqual([x['stage'] for x in r['secondary_errors']],['secondary_state_error','rng_restore']); self.assertTrue(rt.restored)


if __name__=='__main__': unittest.main(verbosity=2)
