#!/usr/bin/env python3
"""N7-A CPU synthetic tests; no official model imports, real checkpoint, or GPU."""
import ast
from collections import OrderedDict
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
s=importlib.util.spec_from_file_location("native_smoke",Path(__file__).with_name("smoke_native.py"))
m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
np=m.np


def cli(root,out):
    return ["--runtime-dir",str(root/"runtime"),"--weight",str(root/"assets/model.pth"),"--clip-weight",str(root/"clip/model.pt"),
            "--vocabulary",str(root/"code/vocabulary.json"),"--asset-audit",str(root/"assets/audit.json"),
            "--dev-dir",str(root/"dev"),"--data-root",str(root/"data"),"--out-dir",str(out)]


def checkpoint_fixture(torch):
    state=OrderedDict()
    for i in range(396): state["backbone_3d.k"+str(i)]=torch.ones(1)
    for i in range(14): state["adapter.k"+str(i)]=torch.ones(1)
    state["global_step"]=torch.tensor([19200],dtype=torch.int64)
    state["task_head.cls_head.weight"]=torch.ones(20,512)
    state["caption_head.caption_logit_scale"]=torch.tensor(4.6)
    top=dict(epoch=128,it=19200,version="fixture",best_metric=0.5629125833511353,best_epoch=120)
    checkpoint=dict(top,model_state=state)
    metadata={key:dict(shape=list(value.shape),storage=dict(storage_type="torch.LongStorage" if value.dtype==torch.int64 else "torch.FloatStorage")) for key,value in state.items()}
    audit=dict(checkpoint=dict(top_level_metadata=top,state_mappings=dict(model_state=dict(tensor_metadata=metadata))))
    return checkpoint,audit


class SmokeTests(unittest.TestCase):
    def test_01_static_python38_import_boundary(self):
        self.assertNotIn("torch",sys.modules); self.assertNotIn("pcseg",sys.modules); self.assertNotIn("softgroup_ops",sys.modules)
        for name in ("prepare_runtime.py","smoke_native.py","test_smoke.py"):
            tree=ast.parse(Path(__file__).with_name(name).read_text(encoding="utf-8"),feature_version=(3,8))
            for node in ast.walk(tree):
                if isinstance(node,ast.Assign):
                    for target in node.targets:
                        if isinstance(target,ast.Subscript) and isinstance(target.value,ast.Attribute):
                            self.assertFalse(isinstance(target.value.value,ast.Name) and target.value.value.id=="sys" and target.value.attr=="modules")
        self.assertEqual(m.sha(Path(__file__).with_name("prepare_runtime.py")),m.PREPARE_SHA)
        self.assertEqual(m.MODEL_CONFIG["MID_CHANNEL"],16); self.assertTrue(m.ADAPTER_CONFIG["LAST_NORM"])
        self.assertTrue({"pcseg/__init__.py","pcseg/models/__init__.py"}.issubset(m.p.package_inits()))

    def test_02_float32_preprocessing_identity_and_failures(self):
        coord=np.array([[1000.011,3.14,-2],[1000.071,3.12,8],[1000.051,3.14,-2],[1000.091,3.12,8]],dtype=np.float32)
        color=np.array([[0,127,255],[255,0,80],[3,2,1],[12,30,90]],dtype=np.uint8)
        result,record=m.preprocess(coord,color,np.arange(4))
        centered=coord-coord.mean(0); scaled=centered*np.float32(50); scaled-=scaled.min(0)
        np.testing.assert_array_equal(result["grid"][:,1:],scaled.astype(np.int64))
        np.testing.assert_array_equal(result["features"][:,:3],color.astype(np.float32)/np.float32(127.5)-np.float32(1))
        np.testing.assert_array_equal(result["features"][:,3:],centered)
        self.assertEqual(result["features"].dtype,np.float32); self.assertEqual(result["center"].dtype,np.float32)
        self.assertTrue(np.all(result["spatial_shape"]>=128)); self.assertFalse(record["GT_read"])
        with self.assertRaisesRegex(ValueError,"float32"): m.preprocess(coord.astype(np.float64),color,np.arange(4))
        with self.assertRaisesRegex(ValueError,"identity"): m.preprocess(coord,color,np.array([1,0,2,3]))
        with self.assertRaisesRegex(ValueError,"nonempty"): m.preprocess(coord[:0],color[:0],np.arange(0))
        bad=coord.copy(); bad[0,0]=np.nan
        with self.assertRaisesRegex(ValueError,"invalid"): m.preprocess(bad,color,np.arange(4))

    def test_03_mapping_nontrivial_voxel_order_exact_partition(self):
        grid=np.array([[0,2,0,3],[0,9,1,4],[0,2,0,3],[0,0,0,0]],dtype=np.int64)
        voxel=grid[[3,0,1]]; index=np.array([1,2,1,0],dtype=np.int32)
        rule=np.array([[1,3,0],[2,0,2],[1,1,0]],dtype=np.int32)
        result=m.validate_mapping(grid,voxel,index,rule)
        self.assertEqual(result["voxels"],3); self.assertTrue(result["each_point_once"])
        bad=rule.copy(); bad[1,2]=0
        with self.assertRaisesRegex(ValueError,"each point"): m.validate_mapping(grid,voxel,index,bad)
        bad=index.copy(); bad[2]=2
        with self.assertRaisesRegex(ValueError,"each point"): m.validate_mapping(grid,voxel,bad,rule)
        bad=voxel.copy(); bad[0,1]=7
        with self.assertRaisesRegex(ValueError,"coordinate"): m.validate_mapping(grid,bad,index,rule)
        with self.assertRaisesRegex(ValueError,"dtype"): m.validate_mapping(grid,voxel,index,rule.astype(np.int64))
        with self.assertRaisesRegex(ValueError,"int64"): m.native_voxelize(None,None,grid.astype(np.int32),np.ones((4,6),dtype=np.float32))

    def test_04_scores_no_raw_normalization_and_original_order(self):
        raw=np.zeros((3,512),dtype=np.float32); raw[:,0]=[1,4,2]
        text=np.zeros((57,512),dtype=np.float32); text[:,1]=1; text[0]=0; text[0,0]=1
        index=np.array([2,0,1,2],dtype=np.int32)
        score,pred=m.full_scores(raw,text,index)
        np.testing.assert_array_equal(score[:,0],[2,1,4,2]); np.testing.assert_array_equal(pred,0)
        normalized=m.normalize_text(text*3)
        np.testing.assert_array_equal(normalized,text)
        with self.assertRaisesRegex(ValueError,"zero"): m.normalize_text(np.zeros((57,512),dtype=np.float32))
        class Tokenizer:
            encoder={str(i):i for i in range(49406)}
            encoder.update({"<|startoftext|>":49406,"<|endoftext|>":49407})
            def encode(self,label): return [320,736,4269] if label=="a red chair" else ([320,1530] if label=="a room" else [123])
        tokens=m.text_tokens(["class"+str(i) for i in range(57)],Tokenizer())
        self.assertEqual(tokens.shape,(57,77)); np.testing.assert_array_equal(tokens[0,:4],[49406,123,49407,0])

    def test_05_restricted_legacy_CPU_roundtrip_and_rejections(self):
        import torch
        seen=set(); module=m.restricted_pickle(torch,seen)
        original=OrderedDict(float=torch.tensor([1.,2.]),long=torch.tensor([3]),metric=np.float32(.5629125833511353))
        stream=io.BytesIO(); torch.save(original,stream,_use_new_zipfile_serialization=False,pickle_protocol=2)
        # Local NumPy2 emits _core; synthesize the exact historical NumPy1 GLOBAL
        # spelling used by the audited checkpoint, without widening the loader.
        data=stream.getvalue().replace(b"cnumpy._core.multiarray\nscalar\n",b"cnumpy.core.multiarray\nscalar\n")
        stream=io.BytesIO(data)
        value=torch.load(stream,map_location="cpu",weights_only=False,pickle_module=module)
        self.assertEqual(value["metric"],.5629125833511353); self.assertTrue(torch.equal(value["float"],original["float"]))
        with self.assertRaises(pickle.UnpicklingError): module.load(io.BytesIO(b"cos\nsystem\n."))
        with self.assertRaises(pickle.UnpicklingError): module.load(io.BytesIO(b"cnumpy._core.multiarray\nscalar\n."))
        for args in (("f8",False,True),("f4",0,True),("f4",False)):
            with self.assertRaises(pickle.UnpicklingError): m.Float32Dtype(*args)
        dtype=m.Float32Dtype("f4",False,True)
        with self.assertRaises(pickle.UnpicklingError): m.scalar_float32(dtype,b"1234")
        with self.assertRaises(pickle.UnpicklingError): dtype.__setstate__((3,">",None,None,None,-1,-1,0))
        dtype.__setstate__((3,"<",None,None,None,-1,-1,0))
        self.assertEqual(m.scalar_float32(dtype,struct.pack("<f",1.25)),1.25)
        for value,encoding in (("abc","latin1"),("abcd","utf8")):
            with self.assertRaises(pickle.UnpicklingError): m.latin1_four(value,encoding)
        with self.assertRaises(pickle.UnpicklingError): m.scalar_float32(dtype,b"123")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.pth"; path.write_bytes(stream.getvalue()); digest=m.sha(path)
            with mock.patch.object(m,"WEIGHT_PATH",path),mock.patch.object(m,"WEIGHT_BYTES",path.stat().st_size),mock.patch.object(m,"WEIGHT_SHA",digest):
                loaded,receipt=m.legacy_load(torch,path)
            self.assertTrue(torch.equal(loaded["long"],original["long"]))
            self.assertEqual(len(receipt["static_allowed_globals"]),7); self.assertEqual(len(receipt["observed_globals"]),5)
            self.assertNotIn("torch.FloatStorage",receipt["observed_globals"])
            with m.verified_handle(path,path,path.stat().st_size,digest) as handle:
                self.assertEqual(handle.tell(),0); self.assertEqual(handle.read(4),stream.getvalue()[:4])
            with self.assertRaisesRegex(ValueError,"SHA"):
                with m.verified_handle(path,path,path.stat().st_size,"0"*64): self.fail("bad hash yielded handle")
            with self.assertRaisesRegex(ValueError,"size"):
                with m.verified_handle(path,path,path.stat().st_size+1,digest): self.fail("bad size yielded handle")
            with self.assertRaisesRegex(ValueError,"path"):
                with m.verified_handle(path,Path(tmp)/"other.pth",path.stat().st_size,digest): self.fail("bad path yielded handle")

    def test_06_all413_allocation_shape_dtype_and_strict_load(self):
        import torch
        checkpoint,audit=checkpoint_fixture(torch)
        groups,record=m.checkpoint_allocation(checkpoint,audit,torch)
        self.assertEqual([len(groups[k]) for k in ("backbone_3d","adapter","auxiliary")],[396,14,3])
        self.assertEqual(record["total_keys"],413)
        bad=copy.deepcopy(checkpoint); bad["model_state"]["extra"]=torch.tensor(1.)
        with self.assertRaisesRegex(ValueError,"413"): m.checkpoint_allocation(bad,audit,torch)
        bad=copy.deepcopy(checkpoint); bad["model_state"]["adapter.k0"]=torch.ones(1,dtype=torch.float64)
        with self.assertRaisesRegex(ValueError,"dtype"): m.checkpoint_allocation(bad,audit,torch)
        bad=copy.deepcopy(checkpoint); bad["model_state"]["adapter.k0"]=torch.ones(2)
        with self.assertRaisesRegex(ValueError,"shape"): m.checkpoint_allocation(bad,audit,torch)
        bad=copy.deepcopy(checkpoint); bad["model_state"]["adapter.k0"][0]=float("nan")
        with self.assertRaisesRegex(ValueError,"nonfinite"): m.checkpoint_allocation(bad,audit,torch)
        model=torch.nn.Module(); model.backbone_3d=torch.nn.Linear(3,2); model.adapter=torch.nn.Linear(2,4)
        good={name:getattr(model,name).state_dict() for name in ("backbone_3d","adapter")}
        m.load_groups(model,good)
        bad=copy.deepcopy(good); bad["backbone_3d"]["weight"]=bad["backbone_3d"]["weight"].T
        with self.assertRaisesRegex(ValueError,"no transpose"): m.load_groups(model,bad)

    def test_07_private_scope_rng_and_state_change_detection(self):
        import torch
        old=list(sys.path); bytecode=sys.dont_write_bytecode; env=dict(os.environ)
        with self.assertRaisesRegex(ValueError,"fixture"):
            with m.private_import_paths(Path("private_runtime")):
                self.assertEqual(sys.path[0],"private_runtime"); raise ValueError("fixture")
        self.assertEqual(sys.path,old); self.assertEqual(sys.dont_write_bytecode,bytecode); self.assertEqual(dict(os.environ),env)
        py=random.getstate(); nr=np.random.get_state(); tr=torch.get_rng_state().clone()
        with m.seeded(torch,devices=()): random.random(); np.random.rand(); torch.rand(4)
        self.assertEqual(random.getstate(),py); np.testing.assert_array_equal(np.random.get_state()[1],nr[1]); self.assertTrue(torch.equal(torch.get_rng_state(),tr))
        model=torch.nn.Sequential(torch.nn.Linear(2,3),torch.nn.BatchNorm1d(3)).eval()
        before=m.fingerprint(model)
        model[1].running_mean[0]+=1
        self.assertNotEqual(before,m.fingerprint(model))
        scripted=torch.jit.script(torch.nn.Linear(2,3))
        m.freeze_script_module(scripted)
        self.assertFalse(scripted.training); self.assertFalse(any(p.requires_grad for p in scripted.parameters()))

    def test_08_dev_identity_reads_only_coord_and_pointid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); dev=root/"dev"; data=root/"data"; scene=data/"train"/m.SCENE; folder=dev/"scenes"/m.SCENE
            scene.mkdir(parents=True); folder.mkdir(parents=True)
            coord=np.arange(12,dtype=np.float32).reshape(4,3); color=np.full((4,3),128,dtype=np.uint8)
            np.save(scene/"coord.npy",coord); np.save(scene/"color.npy",color)
            m.save_npz(folder/"query.npz",coord=coord,point_id=np.arange(4),prob=np.array([123]))
            geometry={name:m.sha(scene/(name+".npy")) for name in ("coord","color")}
            commit=dict(status="committed",scene=m.SCENE,n_points=4,identity_sha256="fixture",files={"query.npz":m.sha(folder/"query.npz")})
            m.write_json(folder/"commit.json",commit)
            run=dict(status="completed",identity=dict(partition="development",split="train",query_input_sha256={str(scene/(name+".npy")):digest for name,digest in geometry.items()}),identity_sha256="fixture",scene_commit_sha256={m.SCENE:m.sha(folder/"commit.json")})
            m.write_json(dev/"run.json",run)
            real=np.load; keys=[]
            class Query:
                def __init__(self,value): self.value=value
                def __enter__(self): return self
                def __exit__(self,*args): self.value.close()
                def __getitem__(self,key):
                    self_test.assertIn(key,("coord","point_id")); keys.append(key); return self.value[key]
            self_test=self
            def loaded(path,**kwargs):
                self.assertNotIn("evaluator",str(path)); value=real(path,**kwargs)
                return Query(value) if Path(path).name=="query.npz" else value
            def bind(path,expected): self.assertEqual(m.sha(path),expected)
            with mock.patch.object(m,"DEV_SHA",m.sha(dev/"run.json")),mock.patch.object(m,"N_POINTS",4),mock.patch.object(m,"GEOMETRY_SHA",geometry),mock.patch.object(np,"load",side_effect=loaded):
                arrays,_=m.load_input(dev,data,bind)
            self.assertEqual(keys,["coord","point_id"]); self.assertEqual(len(arrays["point_id"]),4)

    def test_09_private_runtime_manifest_tamper_and_nooverwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); runtime=root/"runtime"; runtime.mkdir()
            for name in (m.p.NATIVE_NAME,"clip_tokenizer/simple_tokenizer.py","clip_tokenizer/bpe_simple_vocab_16e6.txt.gz"):
                path=runtime/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(b"fixture")
            digest=m.sha(runtime/m.p.NATIVE_NAME)
            records={str(path.relative_to(runtime).as_posix()):dict(runtime_sha256=m.sha(path)) for path in runtime.rglob("*") if path.is_file()}
            manifest=dict(status="completed",source_commit=m.p.COMMIT,source_review_sha256=m.p.REVIEW_SHA,asset_audit_sha256=m.p.AUDIT_SHA,prepare_script_sha256=m.PREPARE_SHA,archive_sha256=m.p.ARCHIVE_SHA,files=records)
            m.write_json(runtime/"runtime_manifest.json",manifest)
            def bind(path,expected=None): self.assertEqual(m.sha(path),expected)
            with mock.patch.dict(os.environ,{"N7_RUNTIME_MANIFEST_SHA256":m.sha(runtime/"runtime_manifest.json")}),mock.patch.object(m.p,"expected_files",return_value=set(records)),mock.patch.object(m.p,"NATIVE_SHA",digest),mock.patch.object(m.p,"TOKENIZER_SHA",digest),mock.patch.object(m.p,"BPE_SHA",digest):
                m.validate_runtime(runtime,bind)
                (runtime/"unexpected.py").write_text("",encoding="utf-8")
                with self.assertRaisesRegex(ValueError,"exact file"): m.validate_runtime(runtime,bind)
            with self.assertRaisesRegex(ValueError,"nonempty"): m.p.prepare(root/"source",root/"clip",root/"bpe/file",root/"native/file",runtime)

    def test_10_deadline_after_success_and_terminal_io_finally(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for delayed in ("summary.json","run.json","progress.json","broken_summary"):
                out=root/delayed.replace(".","_")
                code="""import importlib.util,sys,time
from pathlib import Path
s=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
name=sys.argv[2]; old=m.write_json
def write(path,value,exclusive=False):
    if name=='broken_summary' and Path(path).name=='summary.json': raise OSError('terminal write failure')
    result=old(path,value,exclusive=exclusive)
    if Path(path).name==name and value.get('status')=='completed': time.sleep(.25)
    return result
m.write_json=write
m.execute=(lambda *a:time.sleep(10)) if name=='broken_summary' else (lambda *a:dict(status='completed',completed=True,smoke_passed=True))
sys.exit(m.main(sys.argv[3:]))
"""
                result=subprocess.run([sys.executable,"-I","-B","-c",code,m.__file__,delayed]+cli(root,out)+["--wall-seconds","0.05"],capture_output=True,timeout=10)
                self.assertEqual(result.returncode,2,result.stderr.decode(errors="replace"))
                self.assertEqual(m.p.read_json(out/"run.json")["status"],"budget_exhausted")
                if delayed!="broken_summary": self.assertFalse(m.p.read_json(out/"summary.json")["smoke_passed"])
                with self.assertRaisesRegex(ValueError,"nonempty"): m.main(cli(root,out))
            out=root/"failure"
            with mock.patch.object(m,"execute",side_effect=ValueError("synthetic rejection")):
                self.assertEqual(m.main(cli(root,out)),1)
            self.assertFalse(m.p.read_json(out/"summary.json")["completed"])
            self.assertIn("ValueError: synthetic rejection",m.p.read_json(out/"summary.json")["traceback"])

    def test_11_export_text_with_no_forward_submodule_graphs(self):
        import torch
        class ProjectionWithoutForward(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.weight=torch.nn.Parameter(torch.eye(2))
        class TextOnly(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.projection=ProjectionWithoutForward()
            @torch.jit.export
            def encode_text(self,x):
                return x@self.projection.weight
        scripted=torch.jit.script(TextOnly())
        with self.assertRaisesRegex(RuntimeError,"forward"):
            [child.graph for child in scripted.modules() if hasattr(child,"graph")]
        before=str(scripted.encode_text.graph)
        graphs=m.script_graphs(scripted)
        self.assertEqual([(name,method) for name,method,_ in graphs],[("","encode_text")])
        self.assertEqual(str(scripted.encode_text.graph),before)
        self.assertEqual(list(scripted.projection._c._method_names()),[])


if __name__=="__main__": unittest.main(verbosity=2)
