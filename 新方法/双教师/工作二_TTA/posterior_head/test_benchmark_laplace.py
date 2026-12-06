#!/usr/bin/env python3
"""Small synthetic CPU fixtures; real engineering timing is a separate invocation."""
import ast
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

SPEC=importlib.util.spec_from_file_location('n11_benchmark_tested',Path(__file__).with_name('benchmark_laplace.py'))
M=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)
LSPEC=importlib.util.spec_from_file_location('n11_laplace_fixture',Path(__file__).with_name('laplace.py'))
L=importlib.util.module_from_spec(LSPEC); LSPEC.loader.exec_module(L)


def fixture():
    rng=np.random.default_rng(711)
    rows=np.array([0,1,2,0,3,2],np.int64)
    z=rng.normal(scale=.3,size=(6,57))
    e=np.exp(z-z.max(1,keepdims=True)); e/=e.sum(1,keepdims=True)
    p=np.zeros((4,57)); np.add.at(p,rows,e); p/=p.sum(1,keepdims=True)
    return dict(projected_base=rng.normal(scale=.1,size=(6,12,2)).astype(np.float32),
                projected_novel=rng.normal(scale=.1,size=(6,45,90)).astype(np.float32),
                source_logits=z.astype(np.float32),source_prob=p.astype(np.float32)),rows


class BenchmarkTests(unittest.TestCase):
    def test_01_synthetic_timing_reports_only_engineering(self):
        data,rows=fixture()
        fitted,report=M.benchmark(data,rows,L,lambda:None)
        self.assertTrue(fitted['converged'])
        self.assertEqual(report['total_effective_weight'],4.)
        self.assertEqual(report['prior_precision'],1.)
        self.assertTrue(report['pseudo_targets_for_timing_only'])
        self.assertLessEqual(report['anchor_maxabs'],1e-6)
        self.assertEqual(report['anchor_argmax_disagreements'],0)
        self.assertEqual({k:v['samples'] for k,v in report['prediction_timing'].items()},
                         {'same_MAP':1,'diagonal_eta':128,'joint':128})
        self.assertNotIn('accuracy',report)
        self.assertNotIn('H_A',report)

    def test_02_source_pseudotargets_and_unit_weights_explicit(self):
        data,rows=fixture(); fitted=L.fit_map(data['projected_base'],data['projected_novel'],data['source_logits'],
            rows,data['source_prob'].argmax(1),np.ones(4),1.)
        seen=[]
        def fit(*args,**kwargs):
            np.testing.assert_array_equal(args[4],data['source_prob'].argmax(1))
            np.testing.assert_array_equal(args[5],np.ones(4))
            self.assertEqual(args[6],1.)
            return fitted
        def predict(*args,**kwargs):
            seen.append((args[4].copy(),args[5] if len(args)>5 else None,kwargs.get('diagonal',False)))
            return L.posterior_predict(*args,**kwargs)
        helper=SimpleNamespace(fit_map=fit,posterior_predict=predict)
        M.benchmark(data,rows,helper,lambda:None)
        self.assertEqual(len(seen),4)
        np.testing.assert_array_equal(seen[0][0],np.zeros(92))
        for value in seen[1:]: np.testing.assert_array_equal(value[0],fitted['eta'])
        self.assertIs(seen[2][1],fitted['covariance']); self.assertTrue(seen[2][2])
        self.assertIs(seen[3][1],fitted['covariance']); self.assertFalse(seen[3][2])

    def test_03_anchor_and_convergence_fail_without_retry(self):
        data,rows=fixture()
        changed=dict(data,source_prob=np.roll(data['source_prob'],1,axis=1))
        helper=SimpleNamespace(posterior_predict=L.posterior_predict,fit_map=mock.Mock())
        with self.assertRaisesRegex(ValueError,'eta0'): M.benchmark(changed,rows,helper,lambda:None)
        helper.fit_map.assert_not_called()
        helper.fit_map=mock.Mock(side_effect=L.FitFailure('fixed convergence failure'))
        with self.assertRaisesRegex(L.FitFailure,'fixed convergence failure'): M.benchmark(data,rows,helper,lambda:None)
        self.assertEqual(helper.fit_map.call_count,1)
        def expired(): raise TimeoutError('synthetic CPU deadline')
        with self.assertRaises(TimeoutError): M.benchmark(data,rows,L,expired)

    def test_04_sealed_inputs_read_identity_without_label_member(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); cache=root/'cache'; cache.mkdir()
            n=412; scenes=np.array(['scene0078_02']*379+['scene0152_02']*32+['scene0000_00'])
            ids=np.arange(n,dtype=np.int64); bank=root/'bank.npz'
            # An object label member would fail allow_pickle=False if accidentally read.
            np.savez(bank,scene=scenes,point_id=ids,coord=np.zeros((n,3),np.float32),label=np.array([{}],object))
            payload=dict(selected_bank_row_index=np.arange(379,dtype=np.int64),
                         selected_point_id=ids[:379],bank_row_index=np.arange(2472,dtype=np.int64)%379)
            local=payload['bank_row_index']; payload['point_id']=ids[local]
            payload['selected_visit_count']=np.bincount(local,minlength=379).astype(np.int32)
            payload['source_prob']=np.full((379,57),1/57,np.float32)
            files={}
            for name in ('runtime.json','state.json','input_identity.json','head_state.npz','basis.npz'):
                (cache/name).write_bytes(b'{}'); files[name]=M.sha(cache/name)
            for scene in M.SCENES:
                folder=cache/'scenes'/scene; folder.mkdir(parents=True)
                np.savez(folder/'projected.npz',**payload)
                (folder/'parity.json').write_bytes(b'{}'); (folder/'seal.json').write_bytes(b'{}')
                for name in ('projected.npz','parity.json','seal.json'):
                    files['scenes/%s/%s'%(scene,name)]=M.sha(folder/name)
            M.write(cache/'seal.json',dict(status='sealed',labels_read=False,files=files))
            digest=M.sha(cache/'seal.json')
            M.write(cache/'summary.json',dict(status='completed',engineering_cache_passed=True,
                                            seal_sha256=digest,artifact_sha256=files))
            with mock.patch.object(M,'BANK_SHA',M.sha(bank)):
                data,mapped,seal,identity=M.load_inputs(cache,bank,digest,lambda:None)
                self.assertEqual(identity['scene'],'scene0078_02')
                self.assertEqual(identity['bank_members_read'],['scene','point_id','coord'])
                np.testing.assert_array_equal(mapped,local)
                (cache/'runtime.json').write_bytes(b'changed')
                with self.assertRaises(ValueError): M.load_inputs(cache,bank,digest,lambda:None)

    def test_05_code_limits_and_fixed_options(self):
        for path in (Path(M.__file__),Path(__file__)):
            text=path.read_text(encoding='utf-8'); ast.parse(text,feature_version=(3,8))
            if path==Path(M.__file__): self.assertLessEqual(len(text.splitlines()),180)
        self.assertEqual(M.BUDGET,120)
        self.assertEqual(M.LAPLACE_SHA,M.sha(Path(L.__file__)))
        self.assertEqual(M.os.environ['CUDA_VISIBLE_DEVICES'],'')


if __name__=='__main__': unittest.main()
