#!/usr/bin/env python3
"""Synthetic CPU fixtures only; no Torch/TabICL import, weights, GPU, or real data."""
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

SPEC = importlib.util.spec_from_file_location('n12_smoke_tested',Path(__file__).with_name('smoke.py'))
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)


class Classifier:
    def __init__(self, mode='ok'):
        self.__dict__.update(M.API); self.mode=mode; self.calls=[]; self.state='fixed'; self.fit_count=0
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
        z=x[:,:57].astype(np.float64); z-=z.max(1,keepdims=True); p=np.exp(z); p/=p.sum(1,keepdims=True)
        if self.mode=='parity' and len(self.calls)>1: p=np.roll(p,1,axis=1)
        if self.mode=='state': self.state='changed'
        if self.mode=='nan': p[0,0]=np.nan
        return p


class MockRuntime:
    def __init__(self, mode='ok'): self.clf=Classifier(mode); self.restored=False
    @contextlib.contextmanager
    def scope(self,out):
        before=(random.getstate(),np.random.get_state())
        try:
            random.seed(42); np.random.seed(42); M.write(out/'runtime.json',dict(mock=True,physical_gpu=None)); yield self
        finally:
            random.setstate(before[0]); np.random.set_state(before[1]); self.restored=True
            M.write(out/'rng_state.json',dict(restored=True,mock=True))
    def create(self,path): self.path=path; return self.clf
    def call(self,f,*args): return f(*args)
    def place_model(self,clf): self.placed=True
    def model_hash(self,clf): return clf.state
    def memory(self): return dict(peak_allocated_bytes=0,peak_reserved_bytes=0)


def fixture(root, query_points=60):
    folder=root/'inputs'; folder.mkdir(); n=query_points+57; rng=np.random.default_rng(61107)
    scenes=np.array(['scene0000_00']*query_points+['scene0001_00']*57)
    ids=np.r_[np.arange(query_points),np.arange(57)].astype(np.int64)
    data=dict(row_index=np.arange(n,dtype=np.int64),scene=scenes,point_id=ids,coord=rng.normal(size=(n,3)).astype(np.float32),
              feat=rng.normal(size=(n,256)).astype(np.float32),prob=np.full((n,57),1/57,np.float32))
    labels=np.r_[np.full(query_points,-999),np.arange(57)].astype(np.int64)
    source=folder/'source_support.npz'; bank=folder/'control_memory.npz'; manifest=folder/'manifest.json'; model=folder/'model.ckpt'
    np.savez(source,**data); np.savez_compressed(bank,**{k:data[k] for k in ('scene','point_id','coord')},label=labels)
    model.write_bytes(b'SYNTHETIC NOT A MODEL')
    m=dict(status='completed',control_memory_sha256=M.sha(bank),allowed_labels_by_scene={s:list(range(57)) for s in np.unique(scenes)})
    M.write(manifest,m)
    constants=dict(POINTS=n,SCANS=2,ROOMS=2,SOURCE_SHA=M.sha(source),BANK_SHA=M.sha(bank),MANIFEST_SHA=M.sha(manifest),WEIGHTS_SHA=M.sha(model))
    paths=dict(source_support=source,bank=bank,bank_manifest=manifest,model_path=model)
    argv=[]
    for key,path in paths.items(): argv.extend(['--'+key.replace('_','-'),str(path)])
    return data,labels,paths,constants,argv


class SmokeTests(unittest.TestCase):
    def setUp(self): self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()
    def out(self,name='out'):
        path=self.root/name; path.mkdir(); return path
    def run_main(self,argv,constants,runtime,name='output'):
        out=self.root/name
        with mock.patch.multiple(M,**constants),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            result=M.main(argv+['--out-dir',str(out)],runtime_factory=lambda:runtime)
        return result,out

    def test_01_complete_mock_CLI_seals_before_terminal_and_fixed_API(self):
        data,_,paths,constants,argv=fixture(self.root); runtime=MockRuntime(); writer=M.write; terminal_order=[]
        def observe(path,value):
            if path.name in ('summary.json','run.json','progress.json') and value.get('status')=='completed':
                self.assertTrue((path.parent/'output_seal.json').is_file()); terminal_order.append(path.name)
            return writer(path,value)
        with mock.patch.object(M,'write',side_effect=observe): rc,out=self.run_main(argv,constants,runtime)
        self.assertEqual(rc,0); self.assertEqual(terminal_order,['summary.json','run.json','progress.json'])
        self.assertTrue(runtime.restored); self.assertEqual(runtime.clf.fit_count,1)
        np.testing.assert_array_equal(runtime.clf.context,data['feat'][60:]); np.testing.assert_array_equal(runtime.clf.labels,np.arange(57))
        self.assertEqual([len(x) for x in runtime.clf.calls],[60,1,7,8,16])
        np.testing.assert_array_equal(runtime.clf.calls[-1],data['feat'][:16][::-1])
        with np.load(out/'predictions.npz',allow_pickle=False) as z:
            self.assertEqual(set(z.files),{'row_index','scene','point_id','coord','prob','source_prob','classes'})
            self.assertEqual(z['prob'].shape,(60,57)); np.testing.assert_array_equal(z['source_prob'],data['prob'][:60])
            np.testing.assert_array_equal(z['row_index'],np.arange(60)); np.testing.assert_array_equal(z['classes'],np.arange(57))
        seal=M.read(out/'output_seal.json')
        for name,digest in seal['files'].items(): self.assertEqual(M.sha(out/name),digest)
        cost=M.read(out/'cost.json'); self.assertEqual(len(cost['calls']),6)
        self.assertAlmostEqual(cost['parity_extra_seconds'],sum(x['seconds'] for x in cost['calls'][2:]))
        for name in ('summary.json','run.json','progress.json'):
            record=M.read(out/name); self.assertTrue(record['completed']); self.assertFalse(record['held_labels_read']); self.assertFalse(record['held_scored']); self.assertFalse(record['method_success'])
        self.assertEqual(M.API['n_estimators'],1); self.assertFalse(M.API['allow_auto_download']); self.assertEqual(M.MEMORY['min_batch_size'],50000)

    def test_02_identity_only_choice_ties_and_train_label_seal(self):
        data,labels,paths,constants,_=fixture(self.root); out=self.out(); reader=M.labels_at; rooms=np.array([s[:9] for s in data['scene']])
        def guarded(path,mask):
            self.assertTrue((out/'split_seal.json').is_file()); seal=M.read(out/'split_seal.json')
            self.assertEqual(seal['files']['split.npz'],M.sha(out/'split.npz')); np.testing.assert_array_equal(mask,np.arange(len(labels))>=60)
            return reader(path,mask)
        with mock.patch.object(M,'labels_at',side_effect=guarded): train,query,y,plan=M.split_labels(data,rooms,paths['bank'],M.read(paths['bank_manifest']),out,{})
        self.assertEqual(plan['query_room'],'scene0000'); self.assertEqual(len(train),57); self.assertEqual(len(query),60); np.testing.assert_array_equal(y,np.arange(57))
        rooms=np.array(['scene0002']*57+['scene0001']*57+['scene0003']*3)
        tie_data=dict(data,scene=np.array(['scene0002_00']*57+['scene0001_00']*57+['scene0003_00']*3))
        tie_manifest=dict(allowed_labels_by_scene={s:list(range(57)) for s in np.unique(tie_data['scene'])})
        with mock.patch.object(M,'labels_at',return_value=np.arange(60)%57):
            _,q,_,plan=M.split_labels(tie_data,rooms,paths['bank'],tie_manifest,self.out('ties'),{})
        self.assertEqual(plan['query_room'],'scene0001'); np.testing.assert_array_equal(q,np.arange(57,114))

    def test_03_held_labels_never_interpreted(self):
        data,labels,paths,_,_=fixture(self.root); mask=np.arange(len(labels))>=60
        np.testing.assert_array_equal(M.labels_at(paths['bank'],mask),np.arange(57))
        labels[:60]=999999; np.savez_compressed(paths['bank'],label=labels)
        np.testing.assert_array_equal(M.labels_at(paths['bank'],mask),np.arange(57))
        labels[60]=-1; np.savez(paths['bank'],label=labels)
        with self.assertRaises(ValueError): M.labels_at(paths['bank'],mask)

    def test_04_manifest_and_missing_context_class_fail_before_runtime(self):
        data,_,paths,constants,_=fixture(self.root); rooms=np.array([s[:9] for s in data['scene']]); m=M.read(paths['bank_manifest'])
        m['allowed_labels_by_scene']['scene0001_00']=[0]
        with self.assertRaisesRegex(ValueError,'authorization'): M.split_labels(data,rooms,paths['bank'],m,self.out(),{})
        with mock.patch.object(M,'labels_at',return_value=np.zeros(57,np.int64)):
            with self.assertRaisesRegex(ValueError,'57'): M.split_labels(data,rooms,paths['bank'],M.read(paths['bank_manifest']),self.out('missing'),{})

    def test_05_identity_schema_and_SHA_fail_before_labels(self):
        data,_,paths,constants,_=fixture(self.root)
        with mock.patch.multiple(M,**constants): loaded,_,_,_=M.load_inputs(paths,lambda:None)
        np.testing.assert_array_equal(loaded['feat'],data['feat'])
        bad=dict(data,row_index=data['row_index'][::-1]); np.savez(paths['source_support'],**bad); constants['SOURCE_SHA']=M.sha(paths['source_support'])
        with mock.patch.multiple(M,**constants):
            with self.assertRaisesRegex(ValueError,'row mapping'): M.load_inputs(paths,lambda:None)
        np.savez(paths['source_support'],**data); constants['SOURCE_SHA']=M.sha(paths['source_support']); paths['model_path'].write_bytes(b'changed')
        with mock.patch.multiple(M,**constants):
            with self.assertRaisesRegex(ValueError,'SHA'): M.load_inputs(paths,lambda:None)

    def test_06_parity_class_config_and_model_changes_stop(self):
        data,_,paths,_,_=fixture(self.root)
        for mode in ('parity','bad_classes','bad_manager','state','nan'):
            runtime=MockRuntime(mode)
            with self.assertRaises(ValueError): M.inference(runtime,data,np.arange(60,117),np.arange(60),np.arange(57),paths['model_path'],self.out(mode),lambda:None)
            self.assertEqual(runtime.clf.fit_count,1); self.assertLessEqual(len(runtime.clf.calls),5)
            self.assertTrue((self.root/mode/'cost.json').exists())

    def test_07_OOM_stops_no_retry_preserves_cost_peak_and_rng(self):
        _,_,_,constants,argv=fixture(self.root)
        for mode,count in (('fit_fail',0),('predict_fail',1)):
            runtime=MockRuntime(mode); rc,out=self.run_main(argv,constants,runtime,mode)
            self.assertEqual(rc,1); self.assertEqual(runtime.clf.fit_count,1); self.assertEqual(len(runtime.clf.calls),count)
            self.assertTrue(runtime.restored); self.assertFalse((out/'output_seal.json').exists())
            cost=M.read(out/'cost.json'); self.assertEqual(cost['peak_allocated_bytes'],0); self.assertEqual(cost['calls'][-1]['status'],'failed')
            for name in ('summary.json','run.json','progress.json'):
                record=M.read(out/name); self.assertEqual(record['decision'],'stop'); self.assertFalse(record['completed'])

    def test_08_rng_restored_on_success_and_failure(self):
        before=(random.getstate(),np.random.get_state()); runtime=MockRuntime()
        with self.assertRaises(RuntimeError):
            with runtime.scope(self.out()): random.random(); np.random.random(); raise RuntimeError('fixture')
        self.assertEqual(random.getstate(),before[0]); after=np.random.get_state(); np.testing.assert_array_equal(after[1],before[1][1]); self.assertEqual(after[2:],before[1][2:])

    def test_09_terminal_independent_writes_late_timer_and_deadline(self):
        terminal=M.Terminal(self.out()); writer=M.write; attempted=[]
        def broken(path,value):
            attempted.append(path.name)
            if path.name=='summary.json': raise OSError('fixture denied summary')
            writer(path,value)
        with mock.patch.object(M,'write',side_effect=broken),contextlib.redirect_stderr(io.StringIO()): terminal.fail(RuntimeError('fixture'))
        self.assertEqual(attempted,['summary.json','run.json','progress.json']); self.assertEqual(M.read(terminal.out/'run.json')['decision'],'stop')
        with mock.patch.object(M.os,'_exit') as exit_process: terminal.expire(); exit_process.assert_not_called()
        terminal=M.Terminal(self.out('complete')); terminal.complete({})
        with mock.patch.object(M.os,'_exit') as exit_process: terminal.expire(); exit_process.assert_not_called()
        terminal=M.Terminal(self.out('expired')); terminal.started-=M.BUDGET+1
        with self.assertRaises(TimeoutError): terminal.complete({})
        with mock.patch.object(M.os,'_exit') as exit_process: terminal.expire(); exit_process.assert_called_once_with(124)
        for name in ('summary.json','run.json','progress.json'): self.assertEqual(M.read(terminal.out/name)['status'],'timeout')

    def test_10_changed_input_after_inference_has_no_output_seal(self):
        _,_,paths,constants,argv=fixture(self.root)
        class Tamper(MockRuntime):
            @contextlib.contextmanager
            def scope(self,out):
                with super().scope(out): yield self
                paths['model_path'].write_bytes(b'tampered')
        rc,out=self.run_main(argv,constants,Tamper()); self.assertEqual(rc,1); self.assertFalse((out/'output_seal.json').exists())
        self.assertIn('input changed',M.read(out/'summary.json')['error'])

    def test_11_deadline_before_labels_and_fresh_output(self):
        data,_,paths,constants,argv=fixture(self.root); rooms=np.array([s[:9] for s in data['scene']])
        def expired(): raise TimeoutError('fixture expired')
        with mock.patch.object(M,'labels_at') as reader:
            with self.assertRaises(TimeoutError): M.split_labels(data,rooms,paths['bank'],M.read(paths['bank_manifest']),self.out(),{},expired)
            reader.assert_not_called()
        existing=self.out('existing')
        with self.assertRaises(ValueError): M.main(argv+['--out-dir',str(existing)],runtime_factory=lambda:MockRuntime())

    def test_12_lazy_imports_fixed_limits_and_300_lines(self):
        text=Path(M.__file__).read_text(encoding='utf-8'); ast.parse(text,feature_version=(3,10))
        self.assertLessEqual(len(text.splitlines()),300); self.assertEqual(M.BUDGET,300)
        self.assertNotIn('torch',M.__dict__); self.assertNotIn('tabicl',M.__dict__)
        self.assertNotIn('posterior_head',text); self.assertNotIn('max_batch_size',M.MEMORY)
        self.assertEqual(M.API['device'],'cuda:0'); self.assertEqual(M.API['random_state'],42)


if __name__=='__main__': unittest.main(verbosity=2)
