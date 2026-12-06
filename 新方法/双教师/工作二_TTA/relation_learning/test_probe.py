#!/usr/bin/env python3
"""Synthetic CPU tests for N4. Never load real bank, run encoder, or use CUDA."""
import ast
import copy
import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location("n4_probe",Path(__file__).with_name("run_probe.py"))
p=importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
np=p.np
import torch
torch.set_num_threads(4)


def base_fixture(per_class_room=20,dim=8):
    labels,rooms=[],[]
    for c in range(12):
        for room in (p.A[c%len(p.A)],p.B[c%len(p.B)]):
            labels.extend([c]*per_class_room); rooms.extend([room]*per_class_room)
    labels=np.asarray(labels); rooms=np.asarray(rooms)
    ids=np.arange(len(labels),dtype=np.int64)+100
    features=p.normalize(np.random.default_rng(9).normal(size=(len(labels),dim)).astype(np.float32))
    return ids,labels,rooms,features


class ProbeTests(unittest.TestCase):
    def test_normalization_pair_formula_and_parameter_counts(self):
        x=np.array([[3.,4.],[0.,0.]],dtype=np.float32)
        np.testing.assert_allclose(p.normalize(x),[[.6,.8],[0.,0.]])
        for branch,count in (("linear_relation",513),("embedding_cosine",33088),("nonlinear_relation",32897)):
            model=p.build_model(torch,branch)
            self.assertEqual(sum(v.numel() for v in model.parameters()),count)
            self.assertFalse(any(isinstance(m,torch.nn.Dropout) for m in model.modules()))
        q=torch.tensor([[1.,0.],[0.,1.]])
        s=torch.tensor([[.6,.8]])
        model=p.build_model(torch,"linear_relation",dim=2,hidden=2)
        with torch.no_grad(): model.weight.copy_(torch.tensor([[1.,2.,3.,4.]])); model.bias.fill_(.5)
        expected=(torch.cat([torch.abs(q-s),q*s],dim=1)@model.weight.T+model.bias)
        torch.testing.assert_close(p.relation_scores(torch,"linear_relation",model,q,s),expected)
        torch.testing.assert_close(p.relation_scores(torch,"raw_cosine",None,q,s),q@s.T)

    def test_episode_shared_indices_global_room_sides_base_only(self):
        ids,y,rooms,x=base_fixture()
        one=p.episodes(ids,y,rooms,20261107,steps=8)
        two=p.episodes(ids,y,rooms,20261107,steps=8)
        three=p.episodes(ids,y,rooms,20261108,steps=8)
        for key in one: np.testing.assert_array_equal(one[key],two[key])
        self.assertFalse(np.array_equal(one["support_local_index"],three["support_local_index"]))
        self.assertEqual(one["support_local_index"].shape,(8,4,16))
        for step in range(8):
            si,qi=one["support_local_index"][step],one["query_local_index"][step]
            self.assertFalse(set(rooms[si.ravel()])&set(rooms[qi.ravel()]))
            for j,c in enumerate(one["classes"][step]):
                self.assertEqual(len(np.unique(si[j])),16); self.assertEqual(len(np.unique(qi[j])),16)
                self.assertTrue(np.all(y[si[j]]==c) and np.all(y[qi[j]]==c))
            np.testing.assert_array_equal(ids[si],one["support_bank_index"][step])
        bad=y.copy(); bad[0]=12
        with self.assertRaisesRegex(ValueError,"novel label"):
            p.episodes(ids,bad,rooms,1,steps=1)

    def test_cpu_training_deterministic_three_branches_and_frozen_inference(self):
        ids,y,rooms,x=base_fixture(per_class_room=4,dim=8)
        ep=p.episodes(ids,y,rooms,20261107,steps=3,way=4,support=2,query=2)
        original={k:v.copy() for k,v in ep.items()}
        for branch in p.BRANCHES[1:]:
            first,record=p.train_model(torch,branch,x,ep,20261107,"cpu",steps=3,dim=8,hidden=4)
            second,repeated=p.train_model(torch,branch,x,ep,20261107,"cpu",steps=3,dim=8,hidden=4)
            self.assertEqual(record["final_state_sha256"],repeated["final_state_sha256"])
            self.assertNotEqual(record["initial_state_sha256"],record["final_state_sha256"])
            self.assertEqual(len(record["loss"]),3); self.assertTrue(np.isfinite(record["loss"]).all())
            self.assertFalse(first.training); self.assertFalse(any(v.requires_grad for v in first.parameters()))
        for key in ep: np.testing.assert_array_equal(ep[key],original[key])

    def test_room_exclusion_all_classes_all_scans_and_query_labels_inaccessible(self):
        labels=np.tile(np.arange(57),3)
        rooms=np.repeat(np.array(["scene1000","scene1001","scene1002"]),57)
        x=p.normalize(np.random.default_rng(4).normal(size=(171,8)).astype(np.float32)); pool=np.arange(171)
        a=p.candidate_view(x,labels,rooms,pool,"scene1000")
        self.assertFalse(np.any(a[2]=="scene1000")); self.assertEqual(len(a[3]),114)
        changed=labels.copy(); changed[rooms=="scene1000"]=(changed[rooms=="scene1000"]+7)%57
        b=p.candidate_view(x,changed,rooms,pool,"scene1000")
        for first,second in zip(a,b): np.testing.assert_array_equal(first,second)
        self.assertNotIn("query_labels",inspect.signature(p.predict_room).parameters)
        pred=p.predict_room(torch,"raw_cosine",None,x[:3],*a[:3],device="cpu")
        pred2=p.predict_room(torch,"raw_cosine",None,x[:3],*b[:3],device="cpu")
        np.testing.assert_array_equal(pred,pred2)
        broken=labels.copy(); broken[(rooms!="scene1000")&(labels==56)]=55
        with self.assertRaisesRegex(ValueError,"incomplete"):
            p.candidate_view(x,broken,rooms,pool,"scene1000")
        np.testing.assert_array_equal(p.physical_rooms(np.array(["scene1000_00","scene1000_01"])),["scene1000","scene1000"])

    def test_room_means_not_point_weighted_and_embedding_maps_raw_summary(self):
        features=np.array([[1.,0.]]*4+[[0.,1.],[1.,0.]],dtype=np.float32)
        labels=np.array([0,0,0,0,0,1]); rooms=np.array(["a"]*4+["b","c"])
        summaries,classes,_=p.room_summaries(features,labels,rooms,num_classes=2)
        np.testing.assert_array_equal(classes,[0,0,1])
        scores=p.predict_room(torch,"raw_cosine",None,np.array([[1.,0.]],dtype=np.float32),features,labels,rooms,"cpu",num_classes=2)
        np.testing.assert_allclose(scores,[[.5,1.]])
        model=p.build_model(torch,"embedding_cosine",dim=2,hidden=2)
        q=torch.tensor([[1.,0.]])
        summary=torch.as_tensor(summaries)
        expected=torch.nn.functional.normalize(model(q),dim=-1)@torch.nn.functional.normalize(model(summary),dim=-1).T
        torch.testing.assert_close(p.relation_scores(torch,"embedding_cosine",model,q,summary),expected)

    def test_fixed_control_tie_and_same_control_all_three_gates(self):
        rows=[dict(macro_accuracy=50.,micro_accuracy=60.,class_accuracy=[50.]*45) for _ in range(4)]
        rows[1]["micro_accuracy"]=99.; rows[2]["class_accuracy"]=[49.]*45
        rows[3]=dict(macro_accuracy=51.,micro_accuracy=60.,class_accuracy=[51.]*23+[50.]*22)
        result=p.decision(rows)
        self.assertEqual(result["best_control"],"raw_cosine"); self.assertTrue(result["passed"])
        rows[1]["macro_accuracy"]=50.1
        result=p.decision(rows)
        self.assertEqual(result["best_control"],"linear_relation"); self.assertFalse(result["passed"])
        self.assertFalse(result["gates"]["macro_at_least_one_pp"]); self.assertFalse(result["gates"]["micro_not_lower"])
        rows[1]["macro_accuracy"]=50.; rows[3]["class_accuracy"]=[51.]*22+[50.]*23
        self.assertFalse(p.decision(rows)["gates"]["at_least_23_classes"])

    def test_split_whole_overlap_rooms_and_complete57(self):
        base,y,rooms,x=base_fixture(per_class_room=2)
        novel_y=np.repeat(np.arange(12,57),4)
        novel_r=np.tile(np.array(["scene2000","scene2001","scene2002","scene0126"]),45)
        labels=np.r_[y,novel_y]; room=np.r_[rooms,novel_r]
        result=p.split_indices(labels,room,strict=False)
        self.assertEqual(len(result["excluded_index"]),45)
        self.assertTrue(np.all(room[result["excluded_index"]]=="scene0126"))
        self.assertFalse(set(room[result["query_index"]])&set(room[result["base_index"]]))
        self.assertEqual(len(result["candidate_pool_index"]),len(labels)-45)
        for r in np.unique(room[result["query_index"]]):
            remaining=result["candidate_pool_index"][room[result["candidate_pool_index"]]!=r]
            np.testing.assert_array_equal(np.unique(labels[remaining]),np.arange(57))

    def test_all_eight_sealed_before_label_reader_and_full_cm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"out"; bank=root/"bank"; out.mkdir(); bank.mkdir()
            y=np.repeat(np.arange(12,57),2); qidx=np.arange(len(y)); rooms=np.array(["scene2000","scene2001"]*45)
            p.save_npz(bank/"control_memory.npz",label=y)
            p.write_json(bank/"manifest.json",{},exclusive=True)
            artifacts={"split_identity.npz":p.save_npz(out/"split_identity.npz",query_index=qidx),
                       "candidate_room_indices.npz":p.save_npz(out/"candidate_room_indices.npz",query_rooms=np.unique(rooms))}
            for seed in p.SEEDS:
                prefix=out/f"seed_{seed}"; prefix.mkdir()
                rel=f"seed_{seed}/episodes.npz"; artifacts[rel]=p.save_npz(out/rel,support_bank_index=np.array([1]))
                for branch in p.BRANCHES[1:]:
                    rel=f"seed_{seed}/{branch}.pt"; (out/rel).write_bytes(b"synthetic_model"); artifacts[rel]=p.sha(out/rel)
                    rel=f"seed_{seed}/{branch}_training.json"; artifacts[rel]=p.write_json(out/rel,dict(base_only_training=True),exclusive=True)
                score=np.zeros((4,len(y),57),dtype=np.float32)
                for branch in range(4): score[branch,np.arange(len(y)),y]=1.
                score[3,0]=0.; score[3,0,0]=2.
                rel=f"seed_{seed}/predictions.npz"
                artifacts[rel]=p.save_npz(out/rel,scores=score,predictions=score.argmax(2),query_index=qidx,query_room=rooms)
            with mock.patch.object(p,"load_npz",side_effect=AssertionError("labels accessed before seal")):
                with self.assertRaisesRegex(ValueError,"sealed"):
                    p.evaluate_saved(out,bank,artifacts,lambda *a,**k:None)
            p.write_json(out/"prediction_seal.json",dict(artifacts=artifacts,predictions_before_query_evaluation=True,seeds=list(p.SEEDS),branches=list(p.BRANCHES)),exclusive=True)
            original=p.load_npz; reads=[]
            def observed(path,keys=None):
                if Path(path).name=="control_memory.npz":
                    self.assertEqual(keys,("label",)); self.assertTrue((out/"prediction_seal.json").exists()); reads.append(str(path))
                return original(path,keys)
            with mock.patch.object(p,"BANK_SHA",p.sha(bank/"control_memory.npz")),mock.patch.object(p,"MANIFEST_SHA",p.sha(bank/"manifest.json")),mock.patch.object(p,"load_npz",side_effect=observed):
                summary,cm=p.evaluate_saved(out,bank,artifacts,lambda *a,**k:None)
            self.assertEqual(len(reads),1); self.assertEqual(cm.shape,(2,4,57,57)); self.assertEqual(cm[0,3,12,0],1)
            self.assertEqual(summary["decision"],"stop")
            self.assertGreater(summary["seeds"][0]["rows"][3]["novel_to_base_percent"],0)
            (out/f"seed_{p.SEEDS[-1]}/linear_relation.pt").write_bytes(b"tampered")
            with mock.patch.object(p,"load_npz",side_effect=AssertionError("no labels after tamper")):
                with self.assertRaisesRegex(ValueError,"changed"):
                    p.evaluate_saved(out,bank,artifacts,lambda *a,**k:None)

    def test_cpu_threads_python38_nooverwrite_and_watchdog_finally(self):
        ast.parse(Path(p.__file__).read_text(encoding="utf-8"),feature_version=(3,8))
        self.assertEqual(torch.get_num_threads(),4)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"out"
            with mock.patch.object(p,"execute",side_effect=ValueError("invalid synthetic input")):
                self.assertEqual(p.main(["--bank-dir",str(root/"bank"),"--out-dir",str(out)]),1)
            with self.assertRaisesRegex(ValueError,"nonempty"):
                p.main(["--bank-dir",str(root/"bank"),"--out-dir",str(out)])
            out=root/"timeout"
            code="""import importlib.util,sys,time
from pathlib import Path
s=importlib.util.spec_from_file_location('p',sys.argv[1]); p=importlib.util.module_from_spec(s); s.loader.exec_module(p)
old=p.write_json
def broken(path,value,exclusive=False):
    if Path(path).name=='summary.json': raise OSError('terminal write failed')
    return old(path,value,exclusive=exclusive)
p.write_json=broken
p.execute=lambda *a:time.sleep(10)
sys.exit(p.main(['--bank-dir',sys.argv[2],'--out-dir',sys.argv[3],'--wall-seconds','0.05']))
"""
            result=subprocess.run([sys.executable,"-I","-B","-c",code,p.__file__,str(root/"bank"),str(out)],capture_output=True,timeout=10)
            self.assertEqual(result.returncode,2,result.stderr.decode(errors="replace"))
            run=p.read_json(out/"run.json")
            self.assertEqual(run["status"],"budget_exhausted"); self.assertFalse(run["completed"])
            self.assertFalse((out/"prediction_seal.json").exists())


if __name__=="__main__":
    unittest.main(verbosity=2)
