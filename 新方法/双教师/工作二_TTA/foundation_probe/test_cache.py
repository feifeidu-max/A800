#!/usr/bin/env python3
"""B1 synthetic tests; no torch, official imports, real assets, or GPU."""
import ast
from contextlib import contextmanager, ExitStack
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location("cache_probe",Path(__file__).with_name("cache_sonata.py"))
p=importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
np=p.np


def cli(root,out):
    return ["--source-dir",str(root/"source"),"--weight",str(root/"weights/model.pth"),"--config",str(root/"config/config.json"),
            "--bank-dir",str(root/"bank"),"--dev-dir",str(root/"dev"),"--data-root",str(root/"data"),"--out-dir",str(out)]


class CacheTests(unittest.TestCase):
    def test_frozen_helper_import_CPU_only_and_python38(self):
        self.assertNotIn("torch",sys.modules); self.assertNotIn("sonata",sys.modules)
        for name,digest in p.HELPER_SHA.items():
            self.assertEqual(p.sha(Path(p.__file__).with_name(name)),digest)
        with mock.patch.object(p,"HELPER_SHA",dict(p.HELPER_SHA,**{"smoke_sonata.py":"0"*64})):
            with self.assertRaisesRegex(ValueError,"helper SHA"):
                p.load_helpers()
        ast.parse(Path(p.__file__).read_text(encoding="utf-8"),feature_version=(3,8))
        for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
            self.assertEqual(os.environ[key],"4")

    def test_fixed_new_seed_and_rng_restoration(self):
        expected=int.from_bytes(hashlib.sha256(b"20261106|train|scene0392_00").digest()[:4],"big")
        self.assertEqual(p.scene_seed("scene0392_00"),expected)
        self.assertNotEqual(expected,p.h.SEED)
        calls=[]
        @contextmanager
        def fork(devices):
            calls.append(("fork",devices)); yield; calls.append(("restore",devices))
        torch=mock.Mock(); torch.random.fork_rng.side_effect=fork
        random.seed(123); np.random.seed(123)
        py=random.getstate(); state=np.random.get_state()
        with p.fixed_rng(torch,expected):
            values=(random.random(),np.random.rand())
        self.assertEqual(random.getstate(),py)
        current=np.random.get_state()
        self.assertEqual(current[0],state[0]); np.testing.assert_array_equal(current[1],state[1]); self.assertEqual(current[2:],state[2:])
        with p.fixed_rng(torch,expected): self.assertEqual(values,(random.random(),np.random.rand()))
        torch.manual_seed.assert_called_with(expected); torch.cuda.manual_seed_all.assert_called_with(expected)
        self.assertEqual(calls.count(("restore",[0])),2)

    def test_support_selected_identity_and_exact_coord(self):
        coord=np.arange(18,dtype=np.float32).reshape(6,3)
        memory=dict(coord=coord[[4,1,3]],point_id=np.array([4,1,3]),label=np.array([2,1,0]),scene=np.array(["scene0001_00"]*3))
        indices=np.array([2,0]); feat=np.ones((2,1088),dtype=np.float32)
        payload=p.support_payload(memory,indices,dict(coord=coord),dict(feat=feat))
        np.testing.assert_array_equal(payload["point_id"],[3,4]); np.testing.assert_array_equal(payload["row_index"],[2,0])
        bad=coord.copy(); bad[3,0]+=.001
        with self.assertRaisesRegex(ValueError,"coord mismatch"):
            p.support_payload(memory,indices,dict(coord=bad),dict(feat=feat))
        with self.assertRaisesRegex(ValueError,"invalid support features"):
            p.support_payload(memory,indices,dict(coord=coord),dict(feat=np.ones((2,256),dtype=np.float32)))

    def test_atomic_commit_no_prediction_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); row=dict(scene="scene0001_00",role="support")
            commit=p.commit_scene(out,row,dict(feat=np.ones((2,1088),dtype=np.float32)),dict(scene=row["scene"]))
            folder=out/commit["directory"]
            self.assertEqual(p.sha(folder/"features.npz"),commit["feature_sha256"])
            self.assertEqual(p.sha(folder/"commit.json"),commit["commit_sha256"])
            self.assertEqual(p.h.read_json(folder/"commit.json")["status"],"committed")
            with self.assertRaisesRegex(ValueError,"already committed"):
                p.commit_scene(out,row,dict(feat=np.zeros((2,1088),dtype=np.float32)),dict(scene=row["scene"]))
            self.assertEqual(p.sha(folder/"features.npz"),commit["feature_sha256"])

    def test_plan_fixed_roots_support_rows_and_dev_geometry_hashes(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp); bank=root/"bank"; dev=root/"dev"; data=root/"data"
            bank.mkdir(); dev.mkdir()
            ss,ds="scene0000_00","scene0001_00"
            memory=dict(coord=np.zeros((57,3),dtype=np.float32),label=np.arange(57),scene=np.array([ss]*57),point_id=np.arange(57))
            p.save_npz(bank/"control_memory.npz",memory); control=p.sha(bank/"control_memory.npz")
            manifest=dict(status="completed",control_memory_sha256=control,control_nodes=57,class_unique_budgets={str(i):1 for i in range(57)},
                memory_scenes=[ss],scene_records=[dict(scene=ss,checks=dict(raw_points=57,point_id_is_raw_row=True))])
            p.h.write_json(bank/"manifest.json",manifest,exclusive=True)
            folder=dev/"scenes"/ds; folder.mkdir(parents=True)
            commit=dict(status="committed",scene=ds,identity_sha256="id",n_points=5,files={"query.npz":"query_digest"})
            p.h.write_json(folder/"commit.json",commit,exclusive=True)
            hashes={str((data/"train"/ds/(k+".npy")).resolve()):k+"_digest" for k in p.GEOMETRY}
            run=dict(status="completed",identity_sha256="id",scene_commit_sha256={ds:p.sha(folder/"commit.json")},
                identity=dict(partition="development",split="train",scenes=[dict(scene=ds)],query_input_sha256=hashes))
            p.h.write_json(dev/"run.json",run,exclusive=True)
            for name,value in (("BANK_SHA",p.sha(bank/"manifest.json")),("CONTROL_SHA",control),("DEV_SHA",p.sha(dev/"run.json")),
                               ("SUPPORT_POINTS",57),("SUPPORT_SCENES",1),("DEV_SCENES",(ds,))):
                stack.enter_context(mock.patch.object(p,name,value))
            reads=[]
            def bind(path,expected):
                self.assertEqual(p.sha(path),expected); reads.append(str(path))
            result,rows=p.plan_inputs(bank,dev,data,bind)
            self.assertEqual(len(rows),2); self.assertEqual(rows[0]["bank_rows"],list(range(57)))
            self.assertEqual(rows[0]["expected_hashes"],{})
            self.assertEqual(rows[1]["expected_hashes"],{k:k+"_digest" for k in p.GEOMETRY})
            self.assertEqual(rows[1]["query_binding"]["query_sha256"],"query_digest")
            self.assertFalse(any("evaluator" in path or "segment" in path for path in reads))
            np.testing.assert_array_equal(result["label"],memory["label"])

    def test_all_geometry_prefrozen_single_model_full_fake_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp); out=root/"out"; out.mkdir(); source=root/"source"; (source/"sonata").mkdir(parents=True)
            (source/"sonata/__init__.py").write_text("# synthetic only",encoding="utf-8")
            weight=root/"weight"; weight.write_bytes(b"numeric fixture")
            config=root/"config.json"; config.write_text("{}",encoding="utf-8")
            memory=dict(label=np.array([1,0,2]),scene=np.array(["scene0001_00","scene0000_00","scene0001_00"]),
                        point_id=np.array([2,1,0]),coord=np.zeros((3,3),dtype=np.float32))
            rows=[]; geometry_paths=[]
            for scene,role,indices in (("scene0000_00","support",[1]),("scene0001_00","support",[0,2]),("scene0002_00","dev",[])):
                folder=root/"data/train"/scene; folder.mkdir(parents=True)
                raw=dict(coord=np.array([[0,0,0],[.1,0,0],[.2,0,0]],dtype=np.float32),color=np.ones((3,3),dtype=np.float32),normal=np.ones((3,3),dtype=np.float32))
                paths={}
                for key in p.GEOMETRY:
                    path=folder/(key+".npy"); np.save(path,raw[key]); paths[key]=str(path); geometry_paths.append(str(path))
                for i in indices: memory["coord"][i]=raw["coord"][memory["point_id"][i]]
                rows.append(dict(scene=scene,role=role,raw_points=3,bank_rows=indices,paths=paths,expected_hashes={},query_binding=None))
            calls=[]
            class FakeEncoder:
                def __init__(self,*args):
                    manifest=p.h.read_json(out/"manifest.json")
                    self_case.assertTrue(all(path in manifest["input_sha256"] for path in geometry_paths))
                    calls.append("load")
                    self.before=dict(sha256="same",BN_modules=[],BN_buffers={})
                    self.effective={}; self.runtime=dict(fake=True); self.transform_config=[]
                def extract(self,raw,seed,ids=None):
                    calls.append(seed); n=len(raw["coord"])
                    features=np.repeat(np.arange(n,dtype=np.float32)[:,None],1088,axis=1)
                    if ids is not None: arrays=dict(feat=features[ids])
                    else:
                        shifted=raw["coord"].copy(); lo,hi=shifted.min(0),shifted.max(0)
                        shifted-=[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]]
                        grid=np.floor(shifted/np.array(.02)).astype(np.int64); grid-=grid.min(0)
                        arrays=dict(grid_feat=features,inverse=np.arange(n),point_id=np.arange(n),representative_point_id=np.arange(n),grid_coord=grid)
                    return arrays,dict(seed=seed,raw_points=n,forward_seconds=.01,extract_seconds=.02,peak_allocated_bytes=1,peak_reserved_bytes=2)
                def fingerprint(self): return copy.deepcopy(self.before)
            self_case=self
            stack.enter_context(mock.patch.object(p,"SUPPORT_POINTS",3)); stack.enter_context(mock.patch.object(p,"SUPPORT_SCENES",2))
            stack.enter_context(mock.patch.object(p,"DEV_SCENES",("scene0002_00",)))
            stack.enter_context(mock.patch.object(p,"plan_inputs",return_value=(memory,rows)))
            stack.enter_context(mock.patch.object(p.h,"SOURCE_SHA",{"sonata/__init__.py":p.sha(source/"sonata/__init__.py")}))
            stack.enter_context(mock.patch.object(p.h,"WEIGHT_BYTES",weight.stat().st_size)); stack.enter_context(mock.patch.object(p.h,"WEIGHT_SHA",p.sha(weight)))
            stack.enter_context(mock.patch.object(p.h,"CONFIG_SHA",p.sha(config)))
            args=mock.Mock(source_dir=str(source),weight=str(weight),config=str(config),bank_dir=str(root/"bank"),dev_dir=str(root/"dev"),data_root=str(root/"data"))
            result=p.execute(args,out,lambda *a,**k:None,p.Budget(30),encoder_factory=FakeEncoder)
            self.assertEqual(result["status"],"completed"); self.assertEqual(result["scenes_completed"],3)
            self.assertEqual(result["forward_count"],3); self.assertEqual(calls.count("load"),1)
            self.assertTrue(result["model_unchanged"]); self.assertFalse(result["query_gt_loaded"])
            saved=p.npz(out/"support_sonata.npz")
            self.assertEqual(set(saved),{"feat","label","scene","point_id","coord"})
            np.testing.assert_array_equal(saved["feat"][:,0],memory["point_id"])
            for key in memory: np.testing.assert_array_equal(saved[key],memory[key])
            self.assertEqual(len(result["commits"]),3)
            self.assertFalse(any("segment" in path or "/evaluator/" in path for path in result["input_sha256"]))
            for row in rows:
                commit=p.h.read_json(out/result["commits"][row["scene"]]["directory"]/"commit.json")
                self.assertEqual(commit["geometry_sha256_before"],commit["geometry_sha256_after"])
                self.assertEqual(commit["seed"],p.scene_seed(row["scene"]))

    def test_timeout_during_manifest_commit_serializes_terminal_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"race"
            code="""import importlib.util,sys,time,json
from pathlib import Path
s=importlib.util.spec_from_file_location('c',sys.argv[1])
p=importlib.util.module_from_spec(s); s.loader.exec_module(p)
original=p.h.write_json
waiting=[]
old_check=p.Budget.check
def observed_check(self):
    try: old_check(self)
    except p.BudgetExceeded:
        if p.threading.current_thread() is not p.threading.main_thread():
            waiting.append(True)
        raise
p.Budget.check=observed_check
def delayed(path,value,exclusive=False):
    if Path(path).name=='manifest.json' and value.get('status')=='running':
        with Path(path).open('x',encoding='utf-8') as f:
            f.write('{'); f.flush()
            deadline=time.monotonic()+3
            while not waiting and time.monotonic()<deadline: time.sleep(.01)
            if not waiting: raise RuntimeError('watchdog did not observe budget')
            f.seek(0); json.dump(value,f); f.truncate(); f.flush()
    else: original(path,value,exclusive=exclusive)
p.h.write_json=delayed
def fake_execute(args,out,progress,budget,encoder_factory=None,manifest_store=None):
    if manifest_store is None: raise RuntimeError('main shared manifest store missing')
    manifest_store.write(dict(status='running',completed=False,commits={'kept_scene':{'sha':'kept'}}),exclusive=True)
    time.sleep(10)
p.execute=fake_execute
sys.exit(p.main(sys.argv[2:]))
"""
            result=subprocess.run([sys.executable,"-I","-B","-c",code,p.__file__]+cli(root,out)+["--wall-seconds","0.05"],capture_output=True,timeout=10)
            self.assertEqual(result.returncode,2,result.stderr.decode(errors="replace"))
            for name in ("manifest.json","run.json","progress.json","summary.json"):
                value=p.h.read_json(out/name)
                self.assertEqual(value["status"],"budget_exhausted")
                self.assertFalse(value["completed"])
            self.assertEqual(p.h.read_json(out/"manifest.json")["commits"],{"kept_scene":{"sha":"kept"}})
            self.assertNotIn("JSONDecodeError",result.stderr.decode(errors="replace"))

    def test_watchdog_terminal_write_failure_still_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"write_failure"
            code="""import importlib.util,sys,time
from pathlib import Path
s=importlib.util.spec_from_file_location('c',sys.argv[1])
p=importlib.util.module_from_spec(s); s.loader.exec_module(p)
original=p.h.write_json
def broken(path,value,exclusive=False):
    if Path(path).name=='manifest.json' and value.get('status')=='budget_exhausted':
        raise OSError('synthetic terminal write failure')
    return original(path,value,exclusive=exclusive)
p.h.write_json=broken
p.execute=lambda *a,**k:time.sleep(10)
sys.exit(p.main(sys.argv[2:]))
"""
            result=subprocess.run([sys.executable,"-I","-B","-c",code,p.__file__]+cli(root,out)+["--wall-seconds","0.05"],capture_output=True,timeout=5)
            self.assertEqual(result.returncode,2,result.stderr.decode(errors="replace"))
            self.assertEqual(p.h.read_json(out/"run.json")["status"],"budget_exhausted")
            self.assertFalse((out/"support_sonata.npz").exists())

    def test_budget_failure_preserves_attempt_and_blocks_B2(self):
        clock=[0.]; budget=p.Budget(3600,clock=lambda:clock[0]); budget.begin("scene0000_00")
        clock[0]=90.
        with self.assertRaisesRegex(p.BudgetExceeded,"scene budget"):
            budget.check()
        clock[0]=3600.
        with self.assertRaisesRegex(p.BudgetExceeded,"whole B1"):
            budget.check()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"failed"
            with mock.patch.object(p,"execute",side_effect=RuntimeError("incomplete scene")):
                self.assertEqual(p.main(cli(root,out)),1)
            manifest=p.h.read_json(out/"manifest.json")
            self.assertFalse(manifest["completed"]); self.assertFalse(manifest["B2_allowed"])
            with self.assertRaisesRegex(ValueError,"nonempty"):
                p.main(cli(root,out))
            out=root/"wall"
            code=("import importlib.util,sys,time; s=importlib.util.spec_from_file_location('c',sys.argv[1]); "
                  "p=importlib.util.module_from_spec(s); s.loader.exec_module(p); p.execute=lambda *a,**k: time.sleep(10); "
                  "sys.exit(p.main(sys.argv[2:]))")
            result=subprocess.run([sys.executable,"-I","-B","-c",code,p.__file__]+cli(root,out)+["--wall-seconds","0.05"],capture_output=True,timeout=20)
            self.assertEqual(result.returncode,2,result.stderr.decode(errors="replace"))
            for name in ("run.json","progress.json","manifest.json","summary.json"):
                record=p.h.read_json(out/name)
                self.assertEqual(record["status"],"budget_exhausted"); self.assertFalse(record["completed"])
            self.assertFalse((out/"support_sonata.npz").exists())


if __name__=="__main__":
    unittest.main(verbosity=2)
