#!/usr/bin/env python3
"""N11 single-fold cost synthetic CPU fixtures; no real cache, labels or GPU."""
import ast
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from scipy.special import logsumexp

SPEC=importlib.util.spec_from_file_location('n11_single_fold_tested',Path(__file__).with_name('fit_support.py'))
M=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)
LSPEC=importlib.util.spec_from_file_location('n11_single_fold_laplace',Path(__file__).with_name('laplace.py'))
L=importlib.util.module_from_spec(LSPEC); LSPEC.loader.exec_module(L)


def fixture(root):
    # Every class occurs in two rooms. Room A has fewer visits and is selected.
    labels=np.tile(np.arange(57,dtype=np.int64),2)
    rooms=np.array(['scene0000']*57+['scene0001']*57)
    rows=np.r_[np.arange(114),np.arange(57,114)].astype(np.int64)
    rng=np.random.default_rng(614)
    z=rng.normal(scale=.1,size=(len(rows),57))
    prob=np.exp(z-logsumexp(z,axis=1,keepdims=True)); p0=np.zeros((114,57))
    np.add.at(p0,rows,prob); p0/=p0.sum(1,keepdims=True)
    data=dict(base=rng.normal(scale=.05,size=(len(rows),12,2)).astype(np.float32),
              novel=rng.normal(scale=.05,size=(len(rows),45,90)).astype(np.float32),
              z0=z.astype(np.float32),row=rows,p0=p0.astype(np.float32))
    bank=Path(root)/'bank.npz'; np.savez_compressed(bank,label=labels)
    return data,rooms,bank,labels


class SingleFoldTests(unittest.TestCase):
    def setUp(self): self.tmp=tempfile.TemporaryDirectory()
    def tearDown(self): self.tmp.cleanup()
    def out(self,name):
        path=Path(self.tmp.name)/name; path.mkdir(); return path

    def test_01_weights_class_room_point_mass57(self):
        labels=np.r_[np.arange(57),np.array([0,0,0,1])]
        rooms=np.r_[np.full(57,'a'),np.array(['b','b','c','b'])]
        weights,nrooms=M.balanced_weights(labels,rooms)
        np.testing.assert_allclose([weights[labels==c].sum() for c in range(57)],np.ones(57),atol=1e-15)
        self.assertAlmostEqual(weights.sum(),57.)
        self.assertEqual(nrooms[0],3); self.assertEqual(nrooms[1],2)
        self.assertAlmostEqual(weights[57],1/6)
        self.assertAlmostEqual(weights[58],1/6)
        self.assertAlmostEqual(weights[59],1/3)
        self.assertAlmostEqual(weights[60],1/2)
        with self.assertRaises(ValueError): M.balanced_weights(np.arange(56),np.full(56,'a'))

    def test_02_structural_choice_whole_room_and_tie(self):
        rooms=np.array(['scene0000','scene0000','scene0001','scene0002'])
        rows=np.array([0,1,2,3,2,3])
        plan=M.plan_fold(rooms,rows)
        self.assertEqual(plan['held_room'],'scene0000')
        self.assertEqual(plan['held_visits'],2)
        self.assertEqual(plan['train_visits'],4)
        with self.assertRaises(ValueError): M.plan_fold(rooms,np.array([0,1,2]))

    def test_03_label_stream_only_selected_and_seal_precedes_training(self):
        data,rooms,bank,y=fixture(self.tmp.name); out=self.out('cost')
        reader=M.labels_at; calls=[]
        def selected(path,mask):
            self.assertTrue((out/'split_seal.json').is_file())
            self.assertTrue((out/'split.npz').is_file())
            self.assertTrue(np.array_equal(mask,rooms!='scene0000'))
            calls.append(mask.copy()); return reader(path,mask)
        with mock.patch.object(M,'labels_at',side_effect=selected):
            report=M.perform_cost(data,rooms,bank,None,L,out,lambda:None)
        self.assertEqual(len(calls),1)
        self.assertEqual(report['plan']['held_room'],'scene0000')
        self.assertEqual(report['fit']['total_effective_weight'],57.)
        self.assertEqual(report['train_points'],57)
        self.assertEqual(report['held_points'],57)
        self.assertFalse(M.read(out/'fit.json')['held_labels_read'])
        self.assertFalse(M.read(out/'fit.json')['held_scored'])
        with np.load(out/'held_predictions.npz',allow_pickle=False) as saved:
            self.assertEqual(saved['prob'].shape,(4,57,57))
            self.assertEqual(saved['branch'].tolist(),list(M.BRANCHES))
            self.assertNotIn('label',saved.files)
            np.testing.assert_array_equal(saved['prob'][0],data['p0'][:57])

    def test_04_held_label_perturbation_does_not_change_fit_or_prediction(self):
        data,rooms,bank,y=fixture(self.tmp.name)
        first,second=self.out('first'),self.out('second')
        M.perform_cost(data,rooms,bank,None,L,first,lambda:None)
        changed=y.copy(); changed[:57]=-999  # Forbidden held values must never be interpreted.
        np.savez_compressed(bank,label=changed)
        M.perform_cost(data,rooms,bank,None,L,second,lambda:None)
        for name,keys in (('coefficients.npz',('eta','hessian','covariance','train_weights')),
                          ('held_predictions.npz',('prob','pred','bank_row'))):
            with np.load(first/name,allow_pickle=False) as a,np.load(second/name,allow_pickle=False) as b:
                for key in keys: np.testing.assert_array_equal(a[key],b[key])

    def test_05_no_retry_on_convergence_or_deadline_and_same_MAP_calls(self):
        data,rooms,bank,_=fixture(self.tmp.name); out=self.out('calls')
        fitted=L.fit_map(data['base'][data['row']>=57],data['novel'][data['row']>=57],
                        data['z0'][data['row']>=57],data['row'][data['row']>=57]-57,np.arange(57),np.ones(57),1.)
        with mock.patch.object(L,'fit_map',return_value=fitted) as fit, \
             mock.patch.object(L,'posterior_predict',wraps=L.posterior_predict) as predict:
            M.perform_cost(data,rooms,bank,None,L,out,lambda:None)
            fit.assert_called_once()
            np.testing.assert_array_equal(fit.call_args.args[4],np.arange(57))
            np.testing.assert_array_equal(fit.call_args.args[5],np.ones(57))
            self.assertEqual(fit.call_args.args[6],1.)
            self.assertEqual(predict.call_count,4)
            for call in predict.call_args_list[1:]: np.testing.assert_array_equal(call.args[4],fitted['eta'])
            self.assertIs(predict.call_args_list[2].args[5],fitted['covariance'])
            self.assertTrue(predict.call_args_list[2].kwargs['diagonal'])
            self.assertFalse(predict.call_args_list[3].kwargs['diagonal'])
        with mock.patch.object(L,'fit_map',side_effect=L.FitFailure('fixed fail')) as fit:
            with self.assertRaises(L.FitFailure): M.perform_cost(data,rooms,bank,None,L,self.out('fail'),lambda:None)
            fit.assert_called_once()
        def expired(): raise TimeoutError('synthetic budget')
        with mock.patch.object(M,'labels_at') as reader:
            with self.assertRaises(TimeoutError): M.perform_cost(data,rooms,bank,None,L,self.out('timeout'),expired)
            reader.assert_not_called()

    def test_06_seal_paths_SHA_and_cli_stage_budget(self):
        root=self.out('seal'); (root/'x').write_bytes(b'old')
        M.checked_files(root,{'x':M.sha(root/'x')},lambda:None)
        (root/'x').write_bytes(b'new')
        with self.assertRaises(ValueError): M.checked_files(root,{'x':'0'*64},lambda:None)
        for name in ('../x','/x','C:/x','a\\x','a//x'):
            with self.assertRaises(ValueError): M.checked_files(root,{name:'a'*64},lambda:None)
        args=[]
        for key in ('cache-dir','cache-seal-sha256','bank','bank-manifest','laplace-path','out-dir'): args+=['--'+key,'unused']
        with mock.patch('sys.stderr'):
            with self.assertRaises(SystemExit): M.main(args+['--stage','oof'])
            with self.assertRaises(SystemExit): M.main(args+['--wall-seconds','1801'])

    def test_07_terminal_all_files_and_late_timer(self):
        out=self.out('terminal'); terminal=M.Terminal(out)
        terminal.complete(dict(held_labels_read=False,held_scored=False))
        for name in ('summary.json','run.json','progress.json'):
            self.assertEqual(M.read(out/name)['decision'],'cost_completed')
        with mock.patch.object(M.os,'_exit') as exit_process:
            terminal.expire(); exit_process.assert_not_called()
        terminal=M.Terminal(out); attempted=[]; writer=M.write
        def broken(path,value):
            attempted.append(path.name)
            if path.name=='summary.json': raise OSError('synthetic failure')
            writer(path,value)
        with mock.patch.object(M,'write',side_effect=broken): terminal.fail(TimeoutError('budget'))
        self.assertEqual(attempted,['summary.json','run.json','progress.json'])
        self.assertEqual(M.read(out/'run.json')['status'],'timeout')
        self.assertFalse(M.read(out/'progress.json')['completed'])
        terminal.started-=M.BUDGET+1
        with self.assertRaises(TimeoutError): terminal.complete({})

    def test_08_python38_frozen_helper_and_line_budget(self):
        for path in (Path(M.__file__),Path(__file__)):
            text=path.read_text(encoding='utf-8'); ast.parse(text,feature_version=(3,8))
            if path==Path(M.__file__): self.assertLessEqual(len(text.splitlines()),350)
        self.assertEqual(M.sha(Path(L.__file__)),M.LAPLACE_SHA)
        self.assertEqual(M.BUDGET,1800)
        self.assertEqual(M.SCIENCE['total_effective_weight'],57.)
        self.assertEqual(M.os.environ['CUDA_VISIBLE_DEVICES'],'')
        self.assertNotIn('torch',M.__dict__)


if __name__=='__main__': unittest.main()
