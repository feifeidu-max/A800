#!/usr/bin/env python3
"""N5-A pure CPU fixtures. No official imports, extension build, weights, or GPU."""
import ast
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
spec=importlib.util.spec_from_file_location("pointsam_smoke",Path(__file__).with_name("smoke_pointsam.py"))
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
np=m.np


def cli(root,out):
    return ["--runtime-dir",str(root/"runtime"),"--dependency-dir",str(root/"dependency"),"--weight",str(root/"model/model.safetensors"),
            "--dev-dir",str(root/"dev"),"--data-root",str(root/"data"),"--out-dir",str(out)]


class SmokeTests(unittest.TestCase):
    def test_static_import_boundary_and_python38(self):
        self.assertNotIn("torch",sys.modules); self.assertNotIn("pc_sam",sys.modules); self.assertNotIn("torkit3d",sys.modules)
        for name in ("prepare_runtime.py","smoke_pointsam.py","test_smoke.py"):
            text=Path(__file__).with_name(name).read_text(encoding="utf-8")
            ast.parse(text,feature_version=(3,8))
        text=Path(m.__file__).read_text(encoding="utf-8")
        self.assertNotIn("model.forward(",text); self.assertNotIn("replace_with_fused_layernorm",text)
        self.assertNotIn("os.environ[",text); self.assertNotIn("sys.modules[",text)
        self.assertEqual(m.MODEL_CONFIG["patch_embed"],dict(in_channels=6,out_channels=512,num_patches=1024,patch_size=256))

    def test_prepare_only_exact_future_prefix_new_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/"source"; source.mkdir(); out=root/"runtime"
            rel="pc_sam/model/common.py"; dest=source/rel; dest.parent.mkdir(parents=True)
            original=b"# fixture\ndef f(x: list[int]):\n    return x\n"; dest.write_bytes(original)
            source_sha=hashlib.sha256(original).hexdigest(); new_sha=hashlib.sha256(b"from __future__ import annotations\n"+original).hexdigest()
            receipt=dict(commit=m.p.COMMIT,archive_sha256=m.p.ARCHIVE_SHA,executed=False,files={rel:dict(sha256=source_sha)})
            (source/"source_receipt.json").write_text(json.dumps(receipt),encoding="utf-8")
            with mock.patch.object(m.p,"RECEIPT_SHA",m.sha(source/"source_receipt.json")),mock.patch.object(m.p,"SOURCE_SHA",{rel:source_sha}),mock.patch.object(m.p,"PATCHED_SHA",{rel:new_sha}),mock.patch.object(m.p,"RUNTIME_SHA",{rel:new_sha}):
                result=m.p.prepare(source,out)
                self.assertEqual(result["status"],"completed"); self.assertFalse(result["executed"])
                self.assertEqual((out/rel).read_bytes(),b"from __future__ import annotations\n"+original)
                self.assertEqual(dest.read_bytes(),original)
                with self.assertRaisesRegex(ValueError,"nonempty"): m.p.prepare(source,out)
            with self.assertRaisesRegex(ValueError,"escapes"): m.p.inside(source,"../elsewhere")

    def test_prompt_rule_ties_original_ids_and_normalization(self):
        coord=np.array([[0.,0.,0.],[2.,0.,0.],[1.,0.,0.],[-1.,0.,0.],[3.,0.,0.],[4.,0.,0.]],dtype=np.float32)
        prob=np.zeros((6,57),dtype=np.float32)
        # Class 1 and 2 each win three; class 1 wins tie. Positive score tie -> ID0.
        prob[:3,1]=.8; prob[:3,2]=.2; prob[3:,2]=.8; prob[3:,1]=.2
        color=np.full((6,3),255,dtype=np.float32)
        arrays,record=m.sample_and_prompt(coord,prob,np.arange(6),color,sample_size=6)
        self.assertEqual(record["class_id"],1); self.assertEqual(record["positive_original_point_id"],0)
        self.assertEqual(record["negative_original_point_id"],3)
        np.testing.assert_array_equal(arrays["prompt_labels"],[1,0])
        np.testing.assert_allclose(arrays["color"],1)
        np.testing.assert_allclose(arrays["coord"].mean(0),0,atol=1e-7)
        self.assertAlmostEqual(float(np.linalg.norm(arrays["coord"],axis=1).max()),1.,places=6)
        np.testing.assert_array_equal(arrays["prompt_coords"],arrays["coord"][arrays["prompt_sample_index"]])
        np.testing.assert_array_equal(arrays["source_prob"],prob)
        for k,v in arrays.items(): self.assertEqual(record["array_sha256"][k],m.array_sha(v))

    def test_sampling_rng_nonnegative_probability_and_failures(self):
        n=100; coord=np.arange(n*3,dtype=np.float32).reshape(n,3)
        prob=np.zeros((n,57),dtype=np.float32); prob[:,0]=.7; prob[:,1]=.3; prob[1::2,:2]=[.2,.8]
        color=np.ones((n,3),dtype=np.float32)*128
        first,_=m.sample_and_prompt(coord,prob,np.arange(n),color,sample_size=25)
        repeat,_=m.sample_and_prompt(coord,prob,np.arange(n),color,sample_size=25)
        np.testing.assert_array_equal(first["point_id"],np.sort(np.random.default_rng(m.SEED).choice(n,25,replace=False)))
        np.testing.assert_array_equal(first["point_id"],repeat["point_id"])
        self.assertEqual(len(np.unique(first["point_id"])),25)
        uniform=np.zeros_like(prob); uniform[:,0]=1
        with self.assertRaisesRegex(ValueError,"no negative"): m.sample_and_prompt(coord,uniform,np.arange(n),color,sample_size=n)
        with self.assertRaisesRegex(ValueError,"radius"): m.sample_and_prompt(np.zeros_like(coord),prob,np.arange(n),color,sample_size=n)
        with self.assertRaisesRegex(ValueError,"RGB"): m.sample_and_prompt(coord,prob,np.arange(n),color*3,sample_size=n)
        with self.assertRaisesRegex(ValueError,"probabilities"): m.sample_and_prompt(coord,prob*2,np.arange(n),color,sample_size=n)

    def test_strict_state_key_shape_and_output_finiteness(self):
        m.compare_key_shapes({"norm.weight":(4,),"norm.bias":(4,)},{"norm.weight":(4,),"norm.bias":(4,)})
        with self.assertRaisesRegex(ValueError,"keys"): m.compare_key_shapes({"a":(4,)},{"a":(4,),"extra":(1,)})
        with self.assertRaisesRegex(ValueError,"shapes"): m.compare_key_shapes({"a":(4,)},{"a":(5,)})
        values=np.array([[[-1000.,0.,1000.]]]); quality=np.array([[.2]])
        sig=m.check_outputs(values,quality,3); self.assertTrue(np.isfinite(sig).all()); self.assertEqual(sig[0,0,1],.5)
        with self.assertRaisesRegex(ValueError,"shapes"): m.check_outputs(values[:,0],quality,3)
        with self.assertRaisesRegex(ValueError,"nonfinite"): m.check_outputs(values*float("nan"),quality,3)
        source=inspect.getsource(m.strict_load)
        self.assertIn("strict=True",source); self.assertNotIn("strict=False",source)

    def test_private_import_scope_and_rng_restore_without_module_or_env_patch(self):
        original=list(sys.path); env=dict(os.environ); modules=set(sys.modules); old_bytecode=sys.dont_write_bytecode
        with m.private_import_paths(Path("private_runtime"),Path("private_dependency")):
            self.assertEqual(sys.path[:2],["private_runtime","private_dependency"])
            self.assertTrue(sys.dont_write_bytecode)
        self.assertEqual(sys.path,original); self.assertEqual(dict(os.environ),env)
        self.assertEqual(set(sys.modules),modules); self.assertEqual(sys.dont_write_bytecode,old_bytecode)
        @contextmanager
        def fork(devices): yield
        fake=mock.Mock(); fake.random.fork_rng.side_effect=fork
        random.seed(91); np.random.seed(91); py=random.getstate(); nr=np.random.get_state()
        with m.seeded(fake): random.random(); np.random.rand()
        self.assertEqual(random.getstate(),py); np.testing.assert_array_equal(np.random.get_state()[1],nr[1])

    def test_exact_private_dependency_manifest_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); runtime=root/"runtime"; dep=root/"dependency"; runtime.mkdir(); (dep/"torkit3d").mkdir(parents=True)
            rel="pc_sam/__init__.py"; target=runtime/rel; target.parent.mkdir(); target.write_bytes(b"")
            digest=m.sha(target)
            manifest=dict(status="completed",source_commit=m.p.COMMIT,source_receipt_sha256=m.p.RECEIPT_SHA,archive_sha256=m.p.ARCHIVE_SHA,
                          files={rel:dict(runtime_sha256=digest,original_sha256=digest)})
            (runtime/"runtime_manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
            (dep/"torkit3d/__init__.py").write_bytes(b""); (dep/"torkit3d/_C.so").write_bytes(b"not loaded fixture")
            depmeta=dict(status="completed",source_commit=m.DEPENDENCY_COMMIT,files={q.relative_to(dep).as_posix():m.sha(q) for q in (dep/"torkit3d").iterdir()})
            (dep/"dependency_manifest.json").write_text(json.dumps(depmeta),encoding="utf-8")
            seen=[]
            def bind(path,expected=None):
                if expected is not None: self.assertEqual(m.sha(path),expected)
                seen.append(str(path))
            with mock.patch.object(m.p,"RUNTIME_SHA",{rel:digest}),mock.patch.object(m.p,"SOURCE_SHA",{rel:digest}):
                m.validate_assets(runtime,dep,bind)
                self.assertTrue(any(name.endswith("_C.so") for name in seen))
                (dep/"torkit3d/extra.py").write_text("# unverified",encoding="utf-8")
                with self.assertRaisesRegex(ValueError,"whitelist"): m.validate_assets(runtime,dep,bind)

    def test_success_terminal_write_crossing_deadline_cannot_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for delayed_name in ("summary.json","run.json","progress.json"):
                out=root/delayed_name.replace(".json","")
                code="""import importlib.util,sys,time
from pathlib import Path
s=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
old=m.write_json
name=sys.argv[2]
def slow_success(path,value,exclusive=False):
    result=old(path,value,exclusive=exclusive)
    if Path(path).name==name and value.get('status')=='completed':
        time.sleep(.25)
    return result
m.write_json=slow_success
m.execute=lambda *a:dict(status='completed',completed=True,smoke_passed=True,query_GT_read=False,marker='preserve-result')
sys.exit(m.main(sys.argv[3:]))
"""
                result=subprocess.run([sys.executable,"-I","-B","-c",code,m.__file__,delayed_name]+cli(root,out)+["--wall-seconds","0.05"],capture_output=True,timeout=10)
                self.assertEqual(result.returncode,2,result.stderr.decode(errors="replace"))
                for name in ("summary.json","run.json","progress.json"):
                    record=m.p.read_json(out/name)
                    self.assertEqual(record["status"],"budget_exhausted")
                    self.assertFalse(record["completed"]); self.assertFalse(record["smoke_passed"])
                self.assertEqual(m.p.read_json(out/"summary.json")["marker"],"preserve-result")

    def test_nooverwrite_fail_and_watchdog_finally(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"failed"
            with mock.patch.object(m,"execute",side_effect=ValueError("synthetic preflight refusal")):
                self.assertEqual(m.main(cli(root,out)),1)
            self.assertFalse(m.p.read_json(out/"summary.json")["smoke_passed"])
            with self.assertRaisesRegex(ValueError,"nonempty"): m.main(cli(root,out))
            out=root/"timeout"
            code="""import importlib.util,sys,time
from pathlib import Path
s=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
old=m.write_json
def broken(path,value,exclusive=False):
    if Path(path).name=='summary.json': raise OSError('terminal write failure')
    return old(path,value,exclusive=exclusive)
m.write_json=broken; m.execute=lambda *a:time.sleep(10)
sys.exit(m.main(sys.argv[2:]))
"""
            result=subprocess.run([sys.executable,"-I","-B","-c",code,m.__file__]+cli(root,out)+["--wall-seconds","0.05"],capture_output=True,timeout=10)
            self.assertEqual(result.returncode,2,result.stderr.decode(errors="replace"))
            self.assertEqual(m.p.read_json(out/"run.json")["status"],"budget_exhausted")
            self.assertFalse((out/"outputs.npz").exists())


if __name__=="__main__": unittest.main(verbosity=2)
