#!/usr/bin/env python3
"""N7-B bounded CPU fixtures: shuffle, identities, sequential state, seal and budget."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
spec=importlib.util.spec_from_file_location("native_cache",Path(__file__).with_name("cache_native.py"))
c=importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
np=c.np


def cli(root,out):
    return ["--bank-dir",str(root/"bank"),"--runtime-dir",str(root/"runtime"),"--weight",str(root/"assets/model.pth"),
            "--clip-weight",str(root/"clip/model.pt"),"--vocabulary",str(root/"code/vocabulary.json"),"--asset-audit",str(root/"assets/audit.json"),
            "--smoke-dir",str(root/"smoke"),"--smoke-audit",str(root/"audits/smoke.json"),"--data-root",str(root/"data"),"--out-dir",str(out)]


def fixture():
    memory=dict(scene=np.array(["scene0001_00","scene0002_00","scene0001_00","scene0002_00"]),point_id=np.array([1,0,4,3],dtype=np.int64),coord=np.array([[1,1,1],[0,0,0],[4,4,4],[3,3,3]],dtype=np.float32))
    manifest=dict(memory_scenes=["scene0001_00","scene0002_00"],scene_records=[dict(scene=s,checks=dict(raw_points=8,point_id_is_raw_row=True)) for s in ("scene0001_00","scene0002_00")])
    return memory,manifest


class CacheTests(unittest.TestCase):
    def test_01_frozen_helpers_cpu_imports_and_exact485_artifacts(self):
        self.assertNotIn("torch",sys.modules); self.assertNotIn("pcseg",sys.modules); self.assertNotIn("pointcept",sys.modules)
        for name,digest in c.HELPER_SHA.items(): self.assertEqual(c.sha(Path(__file__).with_name(name)),digest)
        for name in ("cache_native.py","test_cache_native.py"):
            ast.parse(Path(__file__).with_name(name).read_text(encoding="utf-8"),feature_version=(3,8))
        names=c.expected_artifacts(["scene%04d_00"%i for i in range(237)])
        self.assertEqual(len(names),485)
        self.assertFalse({"run.json","manifest.json","progress.json","cache_seal.json"}&names)
        self.assertEqual(c.OUTPUT_KEYS,{"row_index","scene","point_id","coord","scores","shuffled_scores","donor_id"})

    def test_02_sattolo_exact_seed_single_cycle_and_global_rng_unchanged(self):
        scene="scene0011_00"; state=np.random.get_state()
        seed=int.from_bytes(hashlib.sha256(b"20261107|N7|fullscene_derangement|train|scene0011_00").digest()[:8],"big")
        self.assertEqual(c.shuffle_seed(scene),seed)
        for n in (2,3,11,53):
            actual,record=c.sattolo(scene,n)
            rng=np.random.Generator(np.random.PCG64(seed)); expected=list(range(n))
            for i in reversed(range(1,n)):
                j=int(rng.integers(i)); expected[i],expected[j]=expected[j],expected[i]
            np.testing.assert_array_equal(actual,expected)
            visited=set(); k=0
            for _ in range(n):
                self.assertNotIn(k,visited); visited.add(k); k=int(actual[k])
            self.assertEqual(k,0); self.assertEqual(len(visited),n)
            self.assertTrue(np.all(actual!=np.arange(n)))
            self.assertEqual(record,dict(raw_points=n,seed=seed,algorithm="Sattolo",bit_generator="PCG64",numpy_version=np.__version__,mapping_sha256=hashlib.sha256(actual.astype(np.int64).tobytes()).hexdigest()))
            repeat,_=c.sattolo(scene,n); np.testing.assert_array_equal(actual,repeat)
        np.testing.assert_array_equal(np.random.get_state()[1],state[1])
        for n in (0,1,True):
            with self.assertRaisesRegex(ValueError,"N>=2"): c.sattolo(scene,n)

    def test_03_interleaved_bank_rows_fullscene_donors_and_no_rejection_by_score(self):
        memory,manifest=fixture()
        with mock.patch.multiple(c,POINTS=4,SCANS=2,ROOMS=2): rows=c.plan_rows(memory,manifest,Path("data").resolve())
        parts=[]
        for row in rows:
            xyz=np.repeat(np.arange(8,dtype=np.float32)[:,None],3,axis=1)
            indices,ids=c.selected_identity(memory,row,xyz)
            permutation,_=c.sattolo(row["scene"],8); donor=permutation[ids]
            all_scores=np.arange(8*57,dtype=np.float32).reshape(8,57)
            part=c.payload(memory,row,xyz,all_scores[ids],all_scores[donor],donor)
            np.testing.assert_array_equal(part["shuffled_scores"],all_scores[part["donor_id"]])
            self.assertTrue(np.all(part["donor_id"]!=part["point_id"]))
            # Equal-score donors are legal; no retry or spatial/semantic filtering.
            same=np.ones((len(ids),57),dtype=np.float32)
            equal=c.payload(memory,row,xyz,same,same,donor); np.testing.assert_array_equal(equal["scores"],equal["shuffled_scores"])
            parts.append(part)
        result=c.assemble(memory,parts[::-1])
        for key in c.IDENTITY_KEYS: self.assertEqual(result[key].tobytes(),memory[key].tobytes())
        np.testing.assert_array_equal(result["row_index"],np.arange(4))
        with self.assertRaisesRegex(ValueError,"incomplete"): c.assemble(memory,parts[:1])
        with self.assertRaisesRegex(ValueError,"duplicate"): c.assemble(memory,parts+parts[:1])
        bad=copy.deepcopy(parts); bad[0]["coord"][0,0]+=1
        with self.assertRaisesRegex(ValueError,"identity"): c.assemble(memory,bad)
        bad=parts[0].copy(); bad["donor_id"]=bad["point_id"].copy()
        with self.assertRaisesRegex(ValueError,"donor"): c.assemble(memory,[bad,parts[1]])
        xyz=np.repeat(np.arange(8,dtype=np.float32)[:,None],3,axis=1); xyz[0,0]=-0.
        with self.assertRaisesRegex(ValueError,"bitwise"): c.selected_identity(memory,rows[1],xyz)

    def test_04_label_arrays_never_accessed_and_selected_score_math_matches_A(self):
        memory,_=fixture()
        class Archive:
            files=["scene","point_id","coord","feat","label","patch"]
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def __getitem__(self,name):
                if name not in c.IDENTITY_KEYS: raise AssertionError("forbidden array access: "+name)
                return memory[name]
        with mock.patch.object(np,"load",return_value=Archive()) as load:
            result=c.read_bank_identity(Path("fixture.npz"))
        self.assertEqual(set(result),set(c.IDENTITY_KEYS)); load.assert_called_once_with(Path("fixture.npz"),allow_pickle=False)
        rng=np.random.default_rng(13); raw=rng.random((7,512),dtype=np.float32); text=rng.random((57,512),dtype=np.float32)
        mapping=np.array([2,2,0,6,1,5,3,4,6],dtype=np.int32); ids=np.array([1,4,8],dtype=np.int64)
        pi,_=c.sattolo("scene0012_00",len(mapping)); donors=pi[ids]
        full,_=c.h.full_scores(raw,text,mapping)
        selected,_=c.h.full_scores(raw,text,np.concatenate((mapping[ids],mapping[donors])))
        np.testing.assert_array_equal(selected[:len(ids)],full[ids]); np.testing.assert_array_equal(selected[len(ids):],full[donors])

    def test_05_sequential_state_prevents_mutation_across_scenes(self):
        initial=dict(sha256="frozen",buffers={"bn":0}); execution=dict(rng="external",backend={"tf32":False})
        c.check_sequence_state(initial,copy.deepcopy(initial),execution,copy.deepcopy(execution))
        changed=copy.deepcopy(initial); changed["buffers"]["bn"]=1
        with self.assertRaisesRegex(ValueError,"buffers"): c.check_sequence_state(initial,changed,execution,execution)
        changed=copy.deepcopy(execution); changed["rng"]="advanced"
        with self.assertRaisesRegex(ValueError,"RNG"): c.check_sequence_state(initial,initial,execution,changed)
        changed=copy.deepcopy(execution); changed["backend"]["tf32"]=True
        with self.assertRaisesRegex(ValueError,"backend"): c.check_sequence_state(initial,initial,execution,changed)

    def test_06_smoke_gate_requires_frozen_passed_path_summary_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); smoke=root/"smoke"; smoke.mkdir(); audit_path=root/"audit.json"; runtime={"fixture":"runtime"}
            state=dict(sha256="fixture-state",tensors={})
            contents={name:{"fixture":True} for name in c.A_FILES}
            contents["model_before.json"]=state; contents["model_after.json"]=state
            contents["input_identity.json"]=dict(checkpoint_sha256=c.h.WEIGHT_SHA,clip_sha256=c.h.CLIP_SHA,runtime_manifest=runtime,model_config=c.h.MODEL_CONFIG,adapter_config=c.h.ADAPTER_CONFIG)
            artifacts={name:c.write_json(smoke/name,value,exclusive=True) for name,value in contents.items()}
            seal=dict(artifacts=artifacts,runner_sha256=c.HELPER_SHA)
            seal_sha=c.write_json(smoke/"output_seal.json",seal,exclusive=True)
            summary=dict(status="completed",completed=True,smoke_passed=True,operator_smoke_passed=True,model_unchanged=True,query_GT_read=False,source_p0_read=False,forward_count=1,text_encode_count=1,artifact_sha256=artifacts,output_seal_sha256=seal_sha,model_state_sha256="fixture-state")
            summary_sha=c.write_json(smoke/"summary.json",summary,exclusive=True)
            audit=dict(passed=True,smoke_out=str(smoke),summary_sha256=summary_sha,output_seal_sha256=seal_sha)
            c.write_json(audit_path,audit,exclusive=True)
            def bound(path,expected=None):
                actual=c.sha(path)
                if expected is not None: c.require(actual==expected,"test input SHA mismatch")
                return actual
            def attempt(value):
                c.write_json(audit_path,value); audit_sha=c.sha(audit_path)
                with mock.patch.multiple(c,SMOKE_AUDIT_SHA=audit_sha,SMOKE_SUMMARY_SHA=summary_sha,SMOKE_SEAL_SHA=seal_sha,MODEL_STATE_SHA="fixture-state"),mock.patch.dict(os.environ,{"N7_SMOKE_AUDIT_SHA256":audit_sha,"N7_SMOKE_OUTPUT_SEAL_SHA256":seal_sha}):
                    return c.smoke_gate(smoke,audit_path,runtime,bound)
            result=attempt(audit); self.assertEqual(result["smoke_model_state_sha256"],"fixture-state")
            for key,value in (("passed",False),("smoke_out",str(root/"other")),("summary_sha256","0"*64),("output_seal_sha256","0"*64)):
                bad=dict(audit); bad[key]=value
                with self.assertRaises(ValueError): attempt(bad)
            (smoke/"outputs.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"SHA"): attempt(audit)

    def test_07_atomic_scene_commit_and_exact_saved_rows(self):
        memory,manifest=fixture()
        with mock.patch.multiple(c,POINTS=4,SCANS=2,ROOMS=2): row=c.plan_rows(memory,manifest,Path("data").resolve())[0]
        xyz=np.repeat(np.arange(8,dtype=np.float32)[:,None],3,axis=1); indices,ids=c.selected_identity(memory,row,xyz)
        pi,_=c.sattolo(row["scene"],8); scores=np.ones((len(ids),57),dtype=np.float32)
        part=c.payload(memory,row,xyz,scores,scores,pi[ids])
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); lock=threading.RLock(); result=c.commit_scene(out,row,part,dict(scene=row["scene"],labels_read=False),lock,c.Budget(5))
            folder=out/result["directory"]
            self.assertFalse((out/".partial"/row["scene"]).exists())
            self.assertEqual(c.sha(folder/"native_rows.npz"),result["native_rows_sha256"])
            with np.load(folder/"native_rows.npz",allow_pickle=False) as stored:
                self.assertEqual(set(stored.files),c.OUTPUT_KEYS)
                for name,value in part.items(): np.testing.assert_array_equal(stored[name],value)
            self.assertEqual(c.read_json(folder/"commit.json")["status"],"committed")
            with self.assertRaisesRegex(ValueError,"already committed"): c.commit_scene(out,row,part,{},lock,c.Budget(5))

    def test_08_deadline_late_completion_and_watchdog_write_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for mode in ("manifest.json","run.json","progress.json","broken_manifest"):
                out=root/mode.replace(".","_")
                code="""import importlib.util,sys,time
from pathlib import Path
s=importlib.util.spec_from_file_location('c',sys.argv[1]); c=importlib.util.module_from_spec(s); s.loader.exec_module(c)
mode=sys.argv[2]; old=c.write_json
def write(path,value,exclusive=False):
    if mode=='broken_manifest' and Path(path).name=='manifest.json': raise OSError('terminal manifest failure')
    result=old(path,value,exclusive=exclusive)
    if Path(path).name==mode and value.get('status')=='completed': time.sleep(.25)
    return result
c.write_json=write
c.execute=(lambda *args:time.sleep(10)) if mode=='broken_manifest' else (lambda *args:dict(status='completed',completed=True,calibration_allowed=True))
sys.exit(c.main(sys.argv[3:]))
"""
                result=subprocess.run([sys.executable,"-I","-B","-c",code,c.__file__,mode]+cli(root,out)+["--wall-seconds","0.05"],capture_output=True,timeout=10)
                self.assertEqual(result.returncode,2,result.stderr.decode(errors="replace"))
                if mode!="broken_manifest":
                    manifest=c.read_json(out/"manifest.json"); self.assertEqual(manifest["status"],"budget_exhausted"); self.assertFalse(manifest["calibration_allowed"]); self.assertFalse(manifest["completed"])
                    with self.assertRaisesRegex(ValueError,"nonempty"): c.main(cli(root,out)+["--wall-seconds","1"])
            with self.assertRaisesRegex(ValueError,"1800"): c.main(cli(root,root/"too_long")+["--wall-seconds","1801"])
            with mock.patch.object(c,"execute",side_effect=ValueError("fixture refusal")):
                self.assertEqual(c.main(cli(root,root/"failure")+["--wall-seconds","2"]),1)
            self.assertFalse(c.read_json(root/"failure/manifest.json")["calibration_allowed"])


if __name__=="__main__": unittest.main(verbosity=2)
