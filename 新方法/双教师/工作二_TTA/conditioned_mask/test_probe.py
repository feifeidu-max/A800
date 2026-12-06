#!/usr/bin/env python3
"""N5-B meaningful CPU fixtures; no model/official imports, GT cache, or GPU."""
import ast
import copy
import hashlib
import importlib.util
import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
spec=importlib.util.spec_from_file_location("n5b_probe",Path(__file__).with_name("run_probe.py"))
p=importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
np=p.np


def cli(root,out):
    return ["--runtime-dir",str(root/"runtime"),"--dependency-dir",str(root/"dependency"),"--weight",str(root/"model/model.safetensors"),
            "--dev-dir",str(root/"dev"),"--data-root",str(root/"data"),"--smoke-dir",str(root/"smoke"),"--out-dir",str(out)]


class ProbeTests(unittest.TestCase):
    def test_fixed_helpers_python38_and_no_external_import(self):
        self.assertNotIn("torch",sys.modules); self.assertNotIn("pc_sam",sys.modules)
        for name,digest in p.HELPER_SHA.items(): self.assertEqual(p.sha(Path(p.__file__).with_name(name)),digest)
        ast.parse(Path(p.__file__).read_text(encoding="utf-8"),feature_version=(3,8))
        self.assertEqual(len(p.expected_artifacts()),49)
        self.assertEqual(p.BRANCHES,("source","positive_only","negative_shuffled","geometry_pool","conditioned"))
        expected=int.from_bytes(hashlib.sha256(b"20261107|N5B|scene0392_00").digest()[:4],"big")
        self.assertEqual(p.seed_for("scene0392_00"),expected)

    def test_fps_ties_nearest_cells_and_no_repeated_indices(self):
        xyz=np.array([[0.,0.,0.],[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.],[0.,0.,0.]])
        ids=np.array([9,5,3,7,11])
        anchors,cells=p.fps_cells(xyz,ids,3)
        self.assertEqual(anchors.tolist(),[2,1,3])
        self.assertEqual(len(set(anchors)),3)
        # Center is tied between all three anchors and belongs to ordinal zero.
        self.assertEqual(cells[0],0)
        duplicate=np.zeros((5,3)); anchors,_=p.fps_cells(duplicate,np.array([5,1,4,2,3]),5)
        np.testing.assert_array_equal(anchors,[1,3,4,2,0])

    def test_negative_assignment_exact_global_optimum_and_lexicographic(self):
        rng=np.random.default_rng(41)
        for _ in range(20):
            n=5; source=rng.integers(0,3,n); target=(source+rng.integers(1,3,n))%3
            coord=rng.integers(0,3,size=(n,3)).astype(float)
            allowed=[]
            for perm in itertools.permutations(range(n)):
                if all(source[perm[i]]!=target[i] for i in range(n)):
                    reward=sum(not np.array_equal(coord[i],coord[perm[i]]) for i in range(n))
                    allowed.append((-reward,perm))
            best=min(allowed)
            perm,report=p.optimal_negative_permutation(np.arange(n),target,source,coord)
            self.assertEqual(tuple(perm),best[1]); self.assertEqual(report["actual_changed"],-best[0])
        coord=np.zeros((4,3)); perm,report=p.optimal_negative_permutation(np.arange(4),np.zeros(4,dtype=int),np.ones(4,dtype=int),coord)
        np.testing.assert_array_equal(perm,np.arange(4)); self.assertEqual(report["actual_changed"],0)
        self.assertFalse(report["identifiable"])

    def test_positive_selection_legal_negative_and_sample_identity(self):
        coord=np.column_stack((np.arange(20,dtype=np.float32),np.zeros((20,2),dtype=np.float32)))
        prob=np.zeros((20,57),dtype=np.float32); prob[:10,0]=.8; prob[:10,1]=.2; prob[10:,1]=.9; prob[10:,0]=.1
        ids=np.arange(20)
        prompts,report=p.make_prompts(coord,prob,ids,4)
        top=prob.argmax(1)
        for j,c in enumerate(prompts["target_class"]):
            pos=prompts["positive_index"][j]; neg=prompts["negative_index"][j]
            self.assertEqual(prompts["cell_index"][pos],j); self.assertEqual(top[pos],c); self.assertNotEqual(top[neg],c)
            self.assertNotEqual(top[prompts["shuffled_negative_index"][j]],c)
        query=dict(coord=coord,prob=prob,point_id=ids)
        first,_,_=p.sample_scene("scene0001_00",query,np.ones((20,3),dtype=np.float32)*255,size=10,k=4)
        again,_,_=p.sample_scene("scene0001_00",query,np.ones((20,3),dtype=np.float32)*255,size=10,k=4)
        np.testing.assert_array_equal(first["point_id"],again["point_id"])
        np.testing.assert_array_equal(first["source_prob"],prob[first["point_id"]])
        self.assertAlmostEqual(float(np.linalg.norm(first["coord"],axis=1).max()),1.,places=6)
        uniform=np.zeros_like(prob); uniform[:,0]=1
        with self.assertRaisesRegex(ValueError,"no legal negative"): p.make_prompts(coord,uniform,ids,4)

    def test_common_postprocess_mean57_ties_empty_and_no_hard_negative(self):
        prob=np.zeros((5,57),dtype=np.float32)
        prob[0,0]=.9; prob[0,1]=.1; prob[1,0]=.7; prob[1,1]=.3
        prob[2,1]=.8; prob[2,0]=.2; prob[3,1]=.8; prob[3,0]=.2; prob[4,56]=1
        masks=np.array([[1,1,0,0,0],[0,1,1,1,0],[0,0,0,0,0]],dtype=bool)
        pred,rec=p.assign_masks(masks,prob,prob.argmax(1))
        self.assertEqual(rec["mask_class"].tolist(),[0,1,-1])
        self.assertEqual(pred[1],0); self.assertEqual(pred[4],56)
        tied=np.array([[1.,0.],[0.,1.]],dtype=np.float64)
        pred,rec=p.assign_masks(np.ones((2,2),dtype=bool),tied,tied.argmax(1))
        self.assertEqual(rec["mask_class"].tolist(),[0,0]); self.assertEqual(rec["owner_prompt"].tolist(),[0,0])
        # There is deliberately no prompt-label override in postprocessing.
        self.assertEqual(pred[1],0)

    def test_equivalence_tolerance_and_threshold_exactness(self):
        x=np.array([[[1.,-1.,2.]]],dtype=np.float32); quality=np.array([[.3]],dtype=np.float32)
        report=p.compare_equivalence(x,x+1e-7,quality,quality+1e-7)
        self.assertTrue(report["passed"])
        report=p.compare_equivalence(np.array([[[1e-7]]]),np.array([[[-1e-7]]]),quality,quality)
        self.assertTrue(report["logits_allclose"]); self.assertFalse(report["threshold_identical"]); self.assertFalse(report["passed"])
        self.assertFalse(p.compare_equivalence(x,x+.1,quality,quality)["passed"])

    def test_literal_gates_old_strong_same_best_control_and_identifiability(self):
        cms=np.zeros((7,5,57,57),dtype=np.int64); pair=np.zeros((7,5,5,3,12),dtype=np.int64)
        for s in range(7):
            for branch in range(5):
                correct=990 if branch==4 else 980
                for c in range(12): cms[s,branch,c,c]=correct; cms[s,branch,c,56]=1000-correct
            pair[s,:4,4,0,0]=10
        records={s:dict(shuffle=dict(actual_changed=16),main_vs_shuffle_changed_points=1,main_vs_geometry_changed_points=1) for s in p.SCENES}
        result=p.summarize(cms,pair,cms.copy(),records)
        self.assertEqual(result["best_control"],"source"); self.assertEqual(result["decision"],"continue_conditional")
        records[p.SCENES[0]]["shuffle"]["actual_changed"]=15
        self.assertEqual(p.summarize(cms,pair,cms,records)["decision"],"stop")
        records[p.SCENES[0]]["shuffle"]["actual_changed"]=16
        pair[4:,:4,4]=0
        self.assertFalse(p.summarize(cms,pair,cms,records)["gates"]["at_least_five_positive_scenes"])
        low=cms.copy(); low[:,4,:,:]=0
        for s in range(7):
            for c in range(12): low[s,4,c,c]=920; low[s,4,c,56]=80
        self.assertFalse(p.summarize(low,pair,low,records)["gates"]["not_below_old_strong"])

    def test_exact_global_seal_before_GT_and_full_sample_CM(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"out"; dev=root/"dev"; out.mkdir(); dev.mkdir()
            p.a.write_json(dev/"run.json",{},exclusive=True)
            artifacts={}; commits={}; records={}
            for name in p.ROOT_FILES:
                if name.endswith(".npz"): artifacts[name]=p.a.save_npz(out/name,x=np.array([1]))
                else: artifacts[name]=p.a.write_json(out/name,{},exclusive=True)
            y=np.r_[np.arange(12),-1]; ids=np.arange(len(y))
            for scene in p.SCENES:
                folder=out/"scenes"/scene; folder.mkdir(parents=True)
                predictions=np.repeat(np.r_[np.arange(12),56][None,:],5,axis=0).astype(np.int16)
                predictions[4,0]=56
                for name in p.SCENE_FILES:
                    relative=f"scenes/{scene}/{name}"
                    if name=="predictions.npz": artifacts[relative]=p.a.save_npz(out/relative,point_id=ids,sample_point_id=np.arange(6),predictions=predictions)
                    elif name.endswith(".npz"): artifacts[relative]=p.a.save_npz(out/relative,x=np.array([1]))
                    else: artifacts[relative]=p.a.write_json(out/relative,{},exclusive=True)
                path=f"evaluator/targets_{scene}.npz"; (dev/"evaluator").mkdir(exist_ok=True)
                digest=p.a.save_npz(dev/path,point_id=ids,target=y)
                commits[scene]=dict(evaluator_files={path:digest},base_counts=[1]*12)
                records[scene]=dict(shuffle=dict(actual_changed=16),main_vs_shuffle_changed_points=1,main_vs_geometry_changed_points=1)
            with mock.patch.object(p,"load_npz",side_effect=AssertionError("GT before seal")):
                with self.assertRaisesRegex(ValueError,"sealed"): p.evaluate(out,dev,commits,records,artifacts,lambda *a,**k:None)
            p.a.write_json(out/"prediction_seal.json",dict(predictions_before_GT=True,artifacts=artifacts),exclusive=True)
            real=p.load_npz; reads=[]
            def observed(path,keys=None):
                if "evaluator" in Path(path).parts:
                    self.assertTrue((out/"prediction_seal.json").is_file()); self.assertEqual(set(artifacts),p.expected_artifacts()); reads.append(str(path))
                return real(path,keys)
            with mock.patch.object(p.a,"DEV_SHA",p.sha(dev/"run.json")),mock.patch.object(p,"load_npz",side_effect=observed):
                result,evaluation,targets=p.evaluate(out,dev,commits,records,artifacts,lambda *a,**k:None)
            self.assertEqual(len(reads),7); self.assertEqual(evaluation["cm"].shape,(7,5,57,57)); self.assertEqual(evaluation["pair_changes"].shape,(7,5,5,3,12))
            self.assertEqual(int(evaluation["cm"][0,4].sum()),12); self.assertEqual(int(evaluation["sample_cm"][0,4].sum()),6)
            self.assertEqual(evaluation["cm"][0,4,0,56],1); self.assertEqual(result["decision"],"stop")
            with (out/"model_after.json").open("a") as f:f.write(" ")
            with mock.patch.object(p,"load_npz",side_effect=AssertionError("no GT if changed")):
                with self.assertRaisesRegex(ValueError,"changed"): p.evaluate(out,dev,commits,records,artifacts,lambda *a,**k:None)

    def test_deadline_after_success_writes_and_watchdog_finally(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for mode in ("slow_success","failed_terminal"):
                out=root/mode
                code="""import importlib.util,sys,time
from pathlib import Path
s=importlib.util.spec_from_file_location('p',sys.argv[1]); p=importlib.util.module_from_spec(s); s.loader.exec_module(p)
mode=sys.argv[2]; old=p.a.write_json
def modified(path,value,exclusive=False):
    if mode=='failed_terminal' and Path(path).name=='summary.json': raise OSError('failed terminal write')
    result=old(path,value,exclusive=exclusive)
    if mode=='slow_success' and Path(path).name=='progress.json' and value.get('status')=='completed': time.sleep(.25)
    return result
p.a.write_json=modified
p.execute=(lambda *a:dict(status='completed',completed=True,decision='stop')) if mode=='slow_success' else (lambda *a:time.sleep(10))
sys.exit(p.main(sys.argv[3:]))
"""
                result=subprocess.run([sys.executable,"-I","-B","-c",code,p.__file__,mode]+cli(root,out)+["--wall-seconds","0.05"],capture_output=True,timeout=10)
                self.assertEqual(result.returncode,2,result.stderr.decode(errors="replace"))
                run=p.a.p.read_json(out/"run.json"); self.assertEqual(run["status"],"budget_exhausted"); self.assertFalse(run["completed"])
                if mode=="slow_success":
                    summary=p.a.p.read_json(out/"summary.json"); self.assertEqual(summary["decision"],"incomplete"); self.assertFalse(summary["completed"])
                with self.assertRaisesRegex(ValueError,"nonempty"): p.main(cli(root,out))


if __name__=="__main__": unittest.main(verbosity=2)
