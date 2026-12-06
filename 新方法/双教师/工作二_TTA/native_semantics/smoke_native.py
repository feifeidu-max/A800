#!/usr/bin/env python3
"""N7-A: one fixed full-scene native semantic smoke, no GT or source probabilities.
Fixed-file restricted legacy loading is not weights_only and not a general sandbox.
"""
import argparse
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import random
import struct
import subprocess
import sys
import threading
import time
import traceback
import types
import numpy as np

PREPARE_SHA="b4539ec12a8bd5b702dfd9db049518abd173d84327b754710d19138724acb801"
ROOT=Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_native_semantics_20261107")
WEIGHT_PATH=ROOT/"assets/regionplc_648b_04e0_v2/sparseunet16_569.pth"
CLIP_PATH=ROOT/"assets/clip_b16_5806_v1/ViT-B-16.pt"
WEIGHT_SHA="3e56b14e634d195c3eb64083dd8b6bd09e97b1660aa7266d63b2c8b4ef9677fc"
CLIP_SHA="5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
WEIGHT_BYTES,CLIP_BYTES=30460004,350837078
VOCAB_SHA="12b76d0006198d74ce7ad52e5eec0c021a287173a25144d6b34ba0a8c297e92f"
DEV_SHA="329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
SCENE,N_POINTS,SEED="scene0392_00",237895,20261107
GEOMETRY_SHA={"coord":"ad577c6bd078664d13c0e26a5e8054188b936ac1eda17b370983da241ed9f2c6",
              "color":"d605b5ca2cee38116c9f68de8e19a250956b52d96bf7e7edfc2dc09c3a34ae50"}
AUX_KEYS={"task_head.cls_head.weight", "caption_head.caption_logit_scale", "global_step"}
MODEL_CONFIG=dict(IN_CHANNEL=6,MID_CHANNEL=16,BLOCK_RESIDUAL=True,BLOCK_REPS=2,NUM_BLOCKS=7,CUSTOM_SP1X1=True)
ADAPTER_CONFIG=dict(EVAL_ONLY=False,NUM_ADAPTER_LAYERS=2,TEXT_DIM=512,LAST_NORM=True,FEAT_NORM=False)


def require(ok,message):
    if not ok: raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()


def trusted_prepare():
    path=Path(__file__).with_name("prepare_runtime.py"); require(sha(path)==PREPARE_SHA,"prepare helper SHA mismatch")
    spec=importlib.util.spec_from_file_location("_n7_prepare",path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


p=trusted_prepare()


def write_json(path,value,exclusive=False):
    path=Path(path); text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if exclusive:
        with path.open("x",encoding="utf-8") as f: f.write(text)
    else:
        tmp=path.with_suffix(".tmp"); tmp.write_text(text,encoding="utf-8"); os.replace(tmp,path)
    return sha(path)


def save_npz(path,**arrays):
    require(all(not np.asarray(v).dtype.hasobject for v in arrays.values()),"object array forbidden")
    with Path(path).open("xb") as f: np.savez(f,**arrays)
    return sha(path)


def array_sha(value):
    a=np.ascontiguousarray(value); h=hashlib.sha256()
    h.update(json.dumps([str(a.dtype),list(a.shape)]).encode()); h.update(a.tobytes()); return h.hexdigest()


def validate_runtime(runtime,bind):
    path=p.inside(runtime,"runtime_manifest.json")
    pinned=os.environ.get("N7_RUNTIME_MANIFEST_SHA256")
    require(pinned and len(pinned)==64,"dispatch must freeze N7_RUNTIME_MANIFEST_SHA256")
    bind(path,pinned); meta=p.read_json(path)
    require(meta["status"]=="completed" and meta["source_commit"]==p.COMMIT and meta["source_review_sha256"]==p.REVIEW_SHA and meta["asset_audit_sha256"]==p.AUDIT_SHA,"runtime source identity")
    require(meta["prepare_script_sha256"]==PREPARE_SHA and meta["archive_sha256"]==p.ARCHIVE_SHA,"runtime preparation identity")
    actual={q.relative_to(runtime).as_posix() for q in runtime.rglob("*") if q.is_file()}
    require(set(meta["files"])==p.expected_files() and actual==p.expected_files()|{"runtime_manifest.json"},"runtime exact file set mismatch")
    for name,row in meta["files"].items():
        file=p.inside(runtime,name); bind(file,row["runtime_sha256"])
        if name in p.SOURCE_SHA: require(row["original_sha256"]==p.SOURCE_SHA[name],"runtime original source hash mismatch")
    bind(runtime/p.NATIVE_NAME,p.NATIVE_SHA)
    bind(runtime/"clip_tokenizer/simple_tokenizer.py",p.TOKENIZER_SHA)
    bind(runtime/"clip_tokenizer/bpe_simple_vocab_16e6.txt.gz",p.BPE_SHA)
    return meta


@contextmanager
def private_import_paths(runtime):
    require(not any(name=="pcseg" or name.startswith("pcseg.") or name in ("softgroup_ops","clip_tokenizer","clip") for name in sys.modules),"private package already imported")
    original=list(sys.path); bytecode=sys.dont_write_bytecode
    try:
        sys.path.insert(0,str(runtime)); sys.dont_write_bytecode=True
        yield
    finally:
        sys.path[:]=original; sys.dont_write_bytecode=bytecode


def verify_import_origins(runtime,inputs):
    result={}
    for name,module in list(sys.modules.items()):
        if name=="pcseg" or name.startswith("pcseg.") or name=="softgroup_ops" or name=="clip_tokenizer" or name.startswith("clip_tokenizer."):
            file=getattr(module,"__file__",None)
            require(file is not None,"unverified namespace package: "+name)
            path=Path(file).resolve(); require(runtime in path.parents and str(path) in inputs,"import escaped verified runtime: "+name)
            result[name]=str(path)
    return result


@contextmanager
def seeded(torch,devices=(0,)):
    py,npr=random.getstate(),np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(devices)):
            random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
            if devices: torch.cuda.manual_seed_all(SEED)
            yield
    finally:
        random.setstate(py); np.random.set_state(npr)


class Float32Dtype:
    def __init__(self,*args):
        if len(args)!=3 or type(args[0]) is not str or args[0]!="f4" or args[1] is not False or args[2] is not True:
            raise pickle.UnpicklingError("only fixed numpy f4 dtype accepted")
        self.ready=False
    def __setstate__(self,state):
        expected=(3,"<",None,None,None,-1,-1,0)
        if type(state) is not tuple or len(state)!=len(expected) or any(type(a) is not type(b) or a!=b for a,b in zip(state,expected)):
            raise pickle.UnpicklingError("unexpected numpy f4 dtype state")
        self.ready=True


def latin1_four(value,encoding):
    if type(value) is not str or len(value)!=4 or encoding!="latin1" or type(encoding) is not str:
        raise pickle.UnpicklingError("only four latin1 bytes accepted")
    try: output=value.encode("latin1")
    except UnicodeError as error: raise pickle.UnpicklingError("invalid latin1 scalar") from error
    if len(output)!=4: raise pickle.UnpicklingError("scalar must have four bytes")
    return output


def scalar_float32(dtype,payload):
    if type(dtype) is not Float32Dtype or not dtype.ready or type(payload) is not bytes or len(payload)!=4:
        raise pickle.UnpicklingError("invalid fixed f4 scalar payload")
    return struct.unpack("<f",payload)[0]


def restricted_pickle(torch,seen):
    allowed={
        ("collections","OrderedDict"):OrderedDict,
        ("torch._utils","_rebuild_tensor_v2"):torch._utils._rebuild_tensor_v2,
        ("torch","FloatStorage"):torch.FloatStorage,
        ("torch","LongStorage"):torch.LongStorage,
        ("numpy","dtype"):Float32Dtype,
        ("numpy.core.multiarray","scalar"):scalar_float32,
        ("_codecs","encode"):latin1_four,
    }
    class RestrictedUnpickler(pickle.Unpickler):
        def find_class(self,module,name):
            key=(module,name)
            if key not in allowed: raise pickle.UnpicklingError("unapproved GLOBAL: "+module+"."+name)
            seen.add(module+"."+name); return allowed[key]
    module=types.ModuleType("n7_fixed_legacy_pickle")
    module.Unpickler=RestrictedUnpickler
    def load(file,**kwargs): return RestrictedUnpickler(file,**kwargs).load()
    module.load=load
    return module


@contextmanager
def verified_handle(path,expected_path,size,digest):
    path=Path(path).resolve(); require(path==Path(expected_path).resolve(),"fixed asset path mismatch")
    with path.open("rb") as stream:
        before=os.fstat(stream.fileno()); require(before.st_size==size,"fixed asset size mismatch")
        h=hashlib.sha256()
        for block in iter(lambda:stream.read(8*1024*1024),b""): h.update(block)
        require(h.hexdigest()==digest,"fixed asset SHA mismatch")
        stream.seek(0); yield stream
        after=os.fstat(stream.fileno())
        require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),"asset changed during same-handle load")


def legacy_load(torch,path):
    seen=set(); module=restricted_pickle(torch,seen)
    with verified_handle(path,WEIGHT_PATH,WEIGHT_BYTES,WEIGHT_SHA) as stream:
        checkpoint=torch.load(stream,map_location="cpu",weights_only=False,pickle_module=module)
    expected_seen={"collections.OrderedDict","torch._utils._rebuild_tensor_v2","numpy.dtype","numpy.core.multiarray.scalar","_codecs.encode"}
    require(seen==expected_seen,"legacy observed GLOBAL set differs; Torch handles storage classes")
    return checkpoint,dict(weights_only=False,map_location="cpu",restricted_pickle_module=True,same_verified_readonly_handle=True,
        static_allowed_globals=sorted(expected_seen|{"torch.FloatStorage","torch.LongStorage"}),observed_globals=sorted(seen),
        storage_resolution="Torch native UnpicklerWrapper StorageType and persistent_load; exact storage dtype checked against 413-key audit",fallback=False)


def checkpoint_allocation(checkpoint,audit,torch):
    require(type(checkpoint) in (dict,OrderedDict) and set(checkpoint)=={"epoch","it","model_state","version","best_metric","best_epoch"},"checkpoint top keys")
    top=audit["checkpoint"]["top_level_metadata"]
    for key in ("epoch","it","version","best_metric","best_epoch"):
        require(type(checkpoint[key]) is type(top[key]) and checkpoint[key]==top[key],"checkpoint metadata mismatch: "+key)
    require((checkpoint["epoch"],checkpoint["it"],checkpoint["best_epoch"],checkpoint["best_metric"])==(128,19200,120,0.5629125833511353),"fixed training metadata differs")
    expected=audit["checkpoint"]["state_mappings"]["model_state"]["tensor_metadata"]
    state=checkpoint["model_state"]
    require(type(state) in (dict,OrderedDict) and len(state)==413 and set(state)==set(expected),"checkpoint exact 413 keys required")
    groups={"backbone_3d":{},"adapter":{},"auxiliary":{}}; tensors={}
    for key,value in state.items():
        meta=expected[key]; dtype={"torch.FloatStorage":torch.float32,"torch.LongStorage":torch.int64}.get(meta["storage"]["storage_type"])
        require(type(value) is torch.Tensor and value.device.type=="cpu" and tuple(value.shape)==tuple(meta["shape"]) and dtype is not None and value.dtype==dtype,"checkpoint tensor shape/dtype/device mismatch: "+key)
        require(bool(torch.isfinite(value).all()),"nonfinite checkpoint tensor: "+key)
        if key.startswith("backbone_3d."): group="backbone_3d"; local=key[len("backbone_3d."):]
        elif key.startswith("adapter."): group="adapter"; local=key[len("adapter."):]
        else: require(key in AUX_KEYS,"unexplained checkpoint key: "+key); group="auxiliary"; local=key
        groups[group][local]=value
        tensors[key]=dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest(),allocation=group)
    require([len(groups[g]) for g in ("backbone_3d","adapter","auxiliary")]==[396,14,3] and set(groups["auxiliary"])==AUX_KEYS,"exact checkpoint allocation mismatch")
    require(tuple(state["task_head.cls_head.weight"].shape)==(20,512) and tuple(state["global_step"].shape)==(1,) and tuple(state["caption_head.caption_logit_scale"].shape)==(),"auxiliary tensor contract")
    return groups,dict(total_keys=413,loaded_keys=410,auxiliary_keys=sorted(AUX_KEYS),tensors=tensors,top_metadata={k:checkpoint[k] for k in top if k!="model_state"},strict=True,automatic_transpose=False)


class Config(dict):
    def __getattr__(self,name):
        try: return self[name]
        except KeyError as error: raise AttributeError(name) from error


def build_model(torch):
    from pcseg.models.vision_backbones_3d.spconv_unet_indoor import SparseUNetIndoor
    from pcseg.models.adapter.vl_adapter import VLAdapter
    model=torch.nn.Module()
    model.backbone_3d=SparseUNetIndoor(Config(MODEL_CONFIG))
    model.adapter=VLAdapter(Config(ADAPTER_CONFIG),16)
    layer=model.adapter.adapter
    require([type(m).__name__ for m in layer]==["Linear","BatchNorm1d","ReLU","Linear","BatchNorm1d","ReLU"],"adapter activation architecture mismatch")
    require(layer[0].in_features==16 and layer[0].out_features==80 and layer[3].in_features==80 and layer[3].out_features==512,"adapter 16-80-512 mismatch")
    return model


def load_groups(model,groups):
    for name in ("backbone_3d","adapter"):
        child=getattr(model,name); expected=child.state_dict(); actual=groups[name]
        require(set(expected)==set(actual),"strict model keys mismatch: "+name)
        require(all(expected[k].shape==actual[k].shape and expected[k].dtype==actual[k].dtype for k in expected),"strict model shapes/dtypes mismatch; no transpose")
        result=child.load_state_dict(actual,strict=True)
        require(not result.missing_keys and not result.unexpected_keys,"strict load returned unmatched keys")


def fingerprint(model):
    tensors={}; total=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        a=value.detach().cpu().contiguous().numpy(); row=dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(a.tobytes()).hexdigest())
        tensors[key]=row; total.update(json.dumps([key,row],sort_keys=True).encode())
    return dict(sha256=total.hexdigest(),tensors=tensors)


def preprocess(coord,color,point_id):
    n=len(coord)
    require(n>0 and coord.shape==(n,3) and color.shape==(n,3) and coord.dtype==np.float32,"nonempty float32 XYZ and Nx3 RGB required")
    require(np.array_equal(point_id,np.arange(n,dtype=np.int64)),"original point identity mismatch")
    require(np.isfinite(coord).all() and np.isfinite(color).all() and np.all((color>=0)&(color<=255)),"invalid XYZ/RGB values")
    center=coord.mean(0); xyz=np.ascontiguousarray(coord-center,dtype=np.float32)
    rgb=color.astype(np.float32)/np.float32(127.5)-np.float32(1.)
    scaled=xyz*np.float32(50.); minimum=scaled.min(0); scaled-=minimum
    require(np.isfinite(scaled).all() and np.max(scaled)<np.iinfo(np.int32).max-128,"voxel coordinate overflow")
    grid=np.zeros((n,4),dtype=np.int64); grid[:,1:]=scaled.astype(np.int64)
    features=np.ascontiguousarray(np.concatenate((rgb,xyz),axis=1),dtype=np.float32)
    shape=np.maximum(grid[:,1:].max(0)+1,128).astype(np.int64)
    arrays=dict(point_id=point_id.astype(np.int64,copy=False),grid=grid,features=features,center=center,grid_shift=minimum,spatial_shape=shape)
    record=dict(original_points=n,center=center.tolist(),float_path="float32 mean/center/multiply/min before int64 truncation",voxel_scale=50.,feature_order="RGB then centered XYZ",spatial_shape=shape.tolist(),rgb_range=[float(rgb.min()),float(rgb.max())],raw_rgb_dtype=str(color.dtype),axis_alignment=False,crop=False,augmentation=False,x4_split=False,GT_read=False,source_p0_read=False,array_sha256={k:array_sha(v) for k,v in arrays.items()})
    return arrays,record


def load_input(dev,data,bind):
    runfile=p.inside(dev,"run.json"); bind(runfile,DEV_SHA); run=p.read_json(runfile)
    require(run["status"]=="completed" and run["identity"]["partition"]=="development" and run["identity"]["split"]=="train","fixed train development identity")
    commitfile=p.inside(dev,"scenes/"+SCENE+"/commit.json"); bind(commitfile,run["scene_commit_sha256"][SCENE]); commit=p.read_json(commitfile)
    require(commit["status"]=="committed" and commit["scene"]==SCENE and commit["n_points"]==N_POINTS and commit["identity_sha256"]==run["identity_sha256"],"fixed scene identity")
    queryfile=p.inside(dev,"scenes/"+SCENE+"/query.npz"); bind(queryfile,commit["files"]["query.npz"])
    with np.load(queryfile,allow_pickle=False) as f:
        coord_query=f["coord"]; ids=f["point_id"]
    raw={}
    for name,digest in GEOMETRY_SHA.items():
        path=p.inside(data,"train/"+SCENE+"/"+name+".npy")
        matches=[value for key,value in run["identity"]["query_input_sha256"].items() if Path(key).resolve()==path]
        require(matches==[digest],"geometry absent from fixed dev identity")
        bind(path,digest); raw[name]=np.load(path,allow_pickle=False)
    require(raw["coord"].dtype==coord_query.dtype and raw["coord"].shape==coord_query.shape and raw["coord"].tobytes()==coord_query.tobytes() and len(coord_query)==N_POINTS,"raw/query coordinates differ")
    return preprocess(raw["coord"],raw["color"],ids)


def validate_mapping(grid,voxel,input_map,rule):
    n=len(grid); m=len(voxel)
    require(n>0 and grid.dtype==np.int64 and grid.shape==(n,4),"invalid nonempty int64 grid")
    require(voxel.dtype==np.int64 and voxel.shape==(m,4) and 0<m<=n,"voxel coordinate contract")
    require(input_map.shape==(n,) and input_map.dtype==np.int32 and np.all((input_map>=0)&(input_map<m)),"input_map contract")
    require(rule.ndim==2 and rule.shape[0]==m and rule.shape[1]>=2 and rule.dtype==np.int32,"rulebook dtype/shape")
    count=rule[:,0].astype(np.int64)
    require(np.all((count>0)&(count<rule.shape[1])) and int(count.sum())==n,"rulebook count invalid")
    active=np.arange(rule.shape[1]-1)[None,:]<count[:,None]
    point=rule[:,1:][active]; owner=np.repeat(np.arange(m),count)
    require(np.array_equal(np.sort(point),np.arange(n)) and np.array_equal(input_map[point],owner),"each point must occur once in matching rulebook voxel")
    require(np.array_equal(voxel[input_map],grid),"voxel/input_map coordinate identity mismatch")
    require(len(np.unique(voxel,axis=0))==m,"duplicate output voxel coordinates")
    return dict(points=n,voxels=m,each_point_once=True,coordinate_identity=True,max_active=int(count.max()))


def native_voxelize(torch,ops,grid,features):
    require(grid.dtype==np.int64 and grid.ndim==2 and grid.shape[1]==4 and len(grid)>0 and grid.flags.c_contiguous,"native requires nonempty contiguous int64 grid")
    require(features.dtype==np.float32 and features.ndim==2 and len(features)==len(grid) and features.flags.c_contiguous and np.isfinite(features).all(),"native requires finite contiguous float32 features")
    require(np.all(grid>=0) and np.all(grid[:,0]==0),"one batch with nonnegative voxel coords required")
    voxel,input_map,rule=ops.voxelization_idx(torch.from_numpy(grid),1,4)
    v,i,r=voxel.numpy(),input_map.numpy(),rule.numpy()
    record=validate_mapping(grid,v,i,r)
    require(torch.cuda.current_device()==0 and torch.cuda.current_stream(0)==torch.cuda.default_stream(0),"native requires cuda:0/default stream")
    output=ops.voxelization(torch.from_numpy(features).to("cuda:0"),rule.to("cuda:0"),4)
    require(output.dtype==torch.float32 and tuple(output.shape)==(len(voxel),features.shape[1]) and bool(torch.isfinite(output).all()),"native voxel feature output contract")
    return output,v,i,r,record


def synthetic_native(torch,ops,out):
    grid=np.array([[0,2,7,1],[0,2,7,1],[0,9,1,4],[0,0,0,0],[0,9,1,4],[0,2,7,1]],dtype=np.int64)
    feats=np.array([[1,2,-3],[3,4,1],[10,0,2],[7,-5,9],[14,4,6],[8,9,5]],dtype=np.float32)
    output,voxel,index,rule,record=native_voxelize(torch,ops,grid,feats)
    actual=output.cpu().numpy(); reference=np.stack([feats[np.all(grid==v,axis=1)].astype(np.float64).mean(0) for v in voxel]).astype(np.float32)
    require(np.allclose(actual,reference,rtol=1e-6,atol=1e-6),"native mode4 mean differs from independent NumPy reference")
    require(np.allclose(actual[index],reference[index],rtol=1e-6,atol=1e-6),"native synthetic inverse restoration mismatch")
    record.update(passed=True,mode=4,max_abs_error=float(np.max(np.abs(actual-reference))),order_compared_by_coordinate=True)
    digest=save_npz(out/"native_operator_smoke.npz",grid=grid,features=feats,voxel_coords=voxel,input_map=index,output_map=rule,actual=actual,reference=reference)
    return record,digest


def text_tokens(labels,tokenizer):
    require(len(labels)==57 and len(set(labels))==57 and all(type(s) is str and s for s in labels),"exact 57 identity labels required")
    require(len(tokenizer.encoder)==49408 and tokenizer.encoder["<|startoftext|>"]==49406 and tokenizer.encoder["<|endoftext|>"]==49407,"standard BPE vocabulary mismatch")
    require(tokenizer.encode("a red chair")==[320,736,4269] and tokenizer.encode("a room")==[320,1530],"fixed standard tokenizer examples differ")
    tokens=np.zeros((57,77),dtype=np.int64)
    for i,label in enumerate(labels):
        values=[49406]+tokenizer.encode(label)+[49407]; require(len(values)<=77,"identity text exceeds CLIP context")
        tokens[i,:len(values)]=values
    return tokens


def normalize_text(value):
    require(value.shape==(57,512) and np.isfinite(value).all(),"text output must be finite 57x512")
    norm=np.linalg.norm(value,axis=1,keepdims=True)
    require(np.all(norm>0),"zero text embedding")
    result=np.ascontiguousarray(value/norm,dtype=np.float32)
    require(np.allclose(np.linalg.norm(result,axis=1),1,rtol=0,atol=2e-6),"text L2 failed")
    return result


def full_scores(raw,text,input_map):
    require(raw.ndim==2 and raw.shape[1]==512 and raw.dtype==np.float32 and text.shape==(57,512) and text.dtype==np.float32,"raw/text score dimensions")
    require(np.isfinite(raw).all() and np.isfinite(text).all() and np.all((input_map>=0)&(input_map<len(raw))),"invalid feature or score map")
    voxel_score=np.ascontiguousarray(raw@text.T,dtype=np.float32)
    scores=np.ascontiguousarray(voxel_score[input_map],dtype=np.float32)
    require(np.isfinite(scores).all(),"nonfinite scores")
    return scores,scores.argmax(1).astype(np.int16)


def freeze_script_module(model):
    model.eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    require(not any(parameter.requires_grad for parameter in model.parameters()),"CLIP parameters not frozen")
    return model


def script_graphs(model):
    """Inspect only existing methods; ScriptModule.graph assumes forward exists."""
    require("encode_text" in model._c._method_names(),"CLIP JIT encode_text method missing")
    graphs=[]
    for name,module in model.named_modules():
        for method in module._c._method_names():
            graphs.append((name,method,module._c._get_method(method).graph))
    return graphs


def encode_text(torch,weight,tokens):
    with verified_handle(weight,CLIP_PATH,CLIP_BYTES,CLIP_SHA) as stream:
        model=torch.jit.load(stream,map_location="cuda:0").eval()
    freeze_script_module(model)
    require(tuple(model.token_embedding.weight.shape)==(49408,512) and tuple(model.positional_embedding.shape)==(77,512) and tuple(model.text_projection.shape)==(512,512),"CLIP B16 text dimensions differ")
    # Fixed official JIT device constants must already agree with visible cuda:0.
    devices=set(); graphs=script_graphs(model)
    for module_name,method_name,graph in graphs:
        for node in graph.findAllNodes("prim::Constant"):
            if "value" in node.attributeNames() and node.kindOf("value")=="s":
                value=node.s("value")
                if value.startswith("cuda"):
                    devices.add(value); require(value in ("cuda","cuda:0"),"CLIP JIT embeds an unexpected CUDA device")
    before=fingerprint(model)
    with torch.inference_mode(): embedding=model.encode_text(torch.from_numpy(tokens).to("cuda:0")).float().cpu().numpy()
    after=fingerprint(model); require(before==after,"CLIP state changed")
    record=dict(weight_sha256=CLIP_SHA,encode_text_count=1,encode_image_count=0,state_before=before,state_after=after,jit_cuda_constants=sorted(devices),inspected_methods=[dict(module=n,method=k) for n,k,_ in graphs],context_length=77,template="identity",token_dtype="int64",autocast=False)
    del model
    return normalize_text(embedding),record


def execute(args,out,progress):
    runtime,dev,data=[Path(v).resolve() for v in (args.runtime_dir,args.dev_dir,args.data_root)]
    inputs={}
    def bind(path,expected=None):
        path=Path(path).resolve(); digest=sha(path); require(expected is None or digest==expected,"input SHA mismatch: "+str(path)); inputs[str(path)]=digest; return digest
    progress("verify_private_runtime_and_fixed_inputs_CPU",0)
    meta=validate_runtime(runtime,bind)
    require(os.environ.get("N7_ASSET_AUDIT_SHA256")==p.AUDIT_SHA,"dispatcher asset audit SHA mismatch")
    bind(args.asset_audit,p.AUDIT_SHA); audit=p.read_json(args.asset_audit)
    require(audit["commit"]==p.COMMIT and audit["hf_revision"]==p.REVISION,"asset audit identity mismatch")
    bind(args.vocabulary,VOCAB_SHA); vocabulary=p.read_json(args.vocabulary); labels=vocabulary["ordered_labels"]
    bind(args.weight,WEIGHT_SHA); bind(args.clip_weight,CLIP_SHA)
    runner={name:bind(Path(__file__).with_name(name)) for name in ("prepare_runtime.py","smoke_native.py","test_smoke.py")}
    arrays,record=load_input(dev,data,bind)
    artifacts={"inputs.npz":save_npz(out/"inputs.npz",**arrays),"preprocess.json":write_json(out/"preprocess.json",record,exclusive=True)}
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="7","only GPU7 authorized")
    require(all(os.environ.get(k)=="4" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")),"dispatcher must set all CPU thread limits to4")
    import torch
    from importlib import metadata as md
    require(sys.version_info[:2]==(3,8) and torch.__version__=="2.1.0+cu118" and md.version("spconv-cu118")=="2.3.6","fixed pointcept ABI required")
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,"one visible GPU required"); torch.cuda.set_device(0)
    gpu=subprocess.run(["nvidia-smi","--id=7","--query-gpu=index,uuid,name","--format=csv,noheader"],capture_output=True,text=True,check=True,timeout=10).stdout.strip().split(",")
    require(len(gpu)==3 and gpu[0].strip()=="7","GPU identity mismatch")
    runtime_info=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,spconv=md.version("spconv-cu118"),ftfy=md.version("ftfy"),regex=md.version("regex"),gpu_uuid=gpu[1].strip(),gpu_name=gpu[2].strip(),physical_gpu=7,cpu_threads=4)
    torch.cuda.reset_peak_memory_stats(0)
    with private_import_paths(runtime),seeded(torch):
        from pcseg.external_libs.softgroup_ops import ops
        from clip_tokenizer.simple_tokenizer import SimpleTokenizer
        progress("synthetic_voxel_mapping_and_GPU_mean_gate",0)
        with torch.inference_mode(): operator,opsha=synthetic_native(torch,ops,out)
        artifacts["native_operator_smoke.npz"]=opsha
        artifacts["native_operator_smoke.json"]=write_json(out/"native_operator_smoke.json",operator,exclusive=True)
        progress("restricted_fixed_legacy_CPU_load",0)
        checkpoint,loader=legacy_load(torch,args.weight); groups,load_record=checkpoint_allocation(checkpoint,audit,torch)
        model=build_model(torch); load_groups(model,groups); model.eval(); model.requires_grad_(False)
        require(not any(m.training for m in model.modules()) and not any(v.requires_grad for v in model.parameters()),"model must be frozen eval")
        load_record["loader"]=loader
        load_record["batchnorm"]={name:dict(eps=m.eps,momentum=m.momentum) for name,m in model.named_modules() if isinstance(m,torch.nn.BatchNorm1d)}
        require(all(v["eps"]==1e-4 and v["momentum"]==.1 for v in load_record["batchnorm"].values()),"official BN configuration differs")
        artifacts["model_load.json"]=write_json(out/"model_load.json",load_record,exclusive=True)
        artifacts["checkpoint_auxiliary.npz"]=save_npz(out/"checkpoint_auxiliary.npz",**{k:v.numpy() for k,v in groups["auxiliary"].items()})
        before=fingerprint(model); artifacts["model_before.json"]=write_json(out/"model_before.json",before,exclusive=True)
        del checkpoint,groups
        progress("official_CLIP_B16_text_only_GPU7",0)
        tokens=text_tokens(labels,SimpleTokenizer()); text,text_record=encode_text(torch,args.clip_weight,tokens)
        artifacts["text_embeddings.npz"]=save_npz(out/"text_embeddings.npz",tokens=tokens,embeddings=text,labels=np.asarray(labels))
        artifacts["text_encoder.json"]=write_json(out/"text_encoder.json",text_record,exclusive=True)
        progress("one_full_scene_native_forward_GPU7",0)
        model.to("cuda:0"); torch.cuda.synchronize(0); started=time.monotonic()
        with torch.inference_mode():
            voxel_features,voxel,index,rule,mapping=native_voxelize(torch,ops,arrays["grid"],arrays["features"])
            batch=dict(voxel_features=voxel_features,voxel_coords=torch.from_numpy(voxel).to("cuda:0"),spatial_shape=arrays["spatial_shape"].tolist(),batch_size=1)
            observed={}
            def capture(module,arguments,output): observed["indices"]=output.indices.detach().cpu().numpy()
            handle=model.backbone_3d.output_layer.register_forward_hook(capture)
            try:
                batch=model.backbone_3d(batch)
                require("indices" in observed and np.array_equal(observed["indices"],voxel),"backbone output voxel order changed")
                batch=model.adapter(batch)
            finally: handle.remove()
            raw=batch["adapter_feats"].float().cpu().numpy()
        torch.cuda.synchronize(0); forward_seconds=time.monotonic()-started
        require(raw.shape==(len(voxel),512) and np.isfinite(raw).all() and np.all(raw>=0),"official final-ReLU adapter output contract")
        after=fingerprint(model); require(before==after,"native model state changed")
        artifacts["model_after.json"]=write_json(out/"model_after.json",after,exclusive=True)
        scores,pred=full_scores(raw,text,index)
        require(scores.shape==(N_POINTS,57) and pred.shape==(N_POINTS,),"all original points must receive57 scores")
        artifacts["voxel_outputs.npz"]=save_npz(out/"voxel_outputs.npz",voxel_coords=voxel,input_map=index,output_map=rule,adapter_features=raw)
        artifacts["outputs.npz"]=save_npz(out/"outputs.npz",point_id=arrays["point_id"],scores=scores,prediction=pred)
        runtime_info["module_paths"]=verify_import_origins(runtime,inputs)
        del model,batch,voxel_features
    artifacts["runtime.json"]=write_json(out/"runtime.json",runtime_info,exclusive=True)
    identity=dict(scene=SCENE,source_commit=p.COMMIT,checkpoint_sha256=WEIGHT_SHA,clip_sha256=CLIP_SHA,seed=SEED,input_sha256=dict(inputs),runtime_manifest=meta,runner_sha256=runner,model_config=MODEL_CONFIG,adapter_config=ADAPTER_CONFIG,query_GT_read=False,source_p0_read=False,auxiliary_original20_class_head_used=False)
    artifacts["input_identity.json"]=write_json(out/"input_identity.json",identity,exclusive=True)
    progress("verify_inputs_and_seal_all_outputs_CPU",1)
    for path,digest in inputs.items(): require(sha(path)==digest,"input changed during smoke: "+path)
    for name,digest in artifacts.items(): require(sha(out/name)==digest,"saved artifact changed: "+name)
    seal=write_json(out/"output_seal.json",dict(artifacts=artifacts,input_sha256=inputs,runner_sha256=runner,query_GT_read=False,source_p0_read=False),exclusive=True)
    return dict(status="completed",completed=True,smoke_passed=True,scene=SCENE,original_points=N_POINTS,voxel_points=len(voxel),scores_shape=list(scores.shape),prediction_counts=np.bincount(pred,minlength=57).tolist(),forward_count=1,text_encode_count=1,forward_seconds=forward_seconds,mapping=mapping,operator_smoke_passed=True,raw_adapter_L2=False,text_L2=True,logit_scale=1.,model_unchanged=True,RNG_state_restored=True,model_state_sha256=before["sha256"],peak_allocated_bytes=torch.cuda.max_memory_allocated(0),peak_reserved_bytes=torch.cuda.max_memory_reserved(0),artifact_sha256=artifacts,output_seal_sha256=seal,query_GT_read=False,source_p0_read=False,method_success=False,formal_eligible=False,unlock_locked_validation=False,automatic_next_stage=False,not_accuracy_result=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime-dir","weight","clip-weight","vocabulary","asset-audit","dev-dir","data-root","out-dir"): parser.add_argument("--"+name,required=True)
    parser.add_argument("--wall-seconds",type=float,default=180.)
    args=parser.parse_args(argv); require(np.isfinite(args.wall_seconds) and 0<args.wall_seconds<=180,"budget must be in(0,180]")
    out=Path(args.out_dir).resolve()
    for value in (args.runtime_dir,args.dev_dir,args.data_root,str(Path(args.weight).parent),str(Path(args.clip_weight).parent),str(Path(args.asset_audit).parent),str(Path(args.vocabulary).parent)):
        root=Path(value).resolve(); require(out!=root and root not in out.parents and out not in root.parents,"output must be isolated")
    out.mkdir(parents=True,exist_ok=True); require(not any(out.iterdir()),"OUT nonempty; no overwrite")
    lock=threading.RLock(); done=threading.Event(); success_verified=threading.Event(); started=time.monotonic()
    state=dict(status="running",phase="start_CPU",index=0,total=1,device="cuda:0",physical_gpu=7,cpu_threads=4,scene=SCENE,seed=SEED,pid=os.getpid(),wall_seconds=args.wall_seconds,completed=False,smoke_passed=False,query_GT_read=False,source_p0_read=False,method_success=False,formal_eligible=False,unlock_locked_validation=False)
    def progress(phase,index,status="running",**extra):
        with lock:
            state.update(phase=phase,index=index,status=status,elapsed_seconds=time.monotonic()-started,**extra)
            write_json(out/"run.json",state); write_json(out/"progress.json",state)
            print("[N7-A]",phase,index,"/1",status,flush=True)
    def fail(status,error,force=False):
        with lock:
            if state["status"]!="running" and not (force and state["status"]=="completed" and not success_verified.is_set()): return
            progress(state["phase"],state["index"],status,error=error,completed=False,smoke_passed=False)
            path=out/"summary.json"; exists=path.exists(); summary=p.read_json(path) if exists else {}
            summary.update(state); write_json(path,summary,exclusive=not exists)
    def watchdog():
        while not done.wait(.1):
            if time.monotonic()-started>=args.wall_seconds:
                with lock:
                    if success_verified.is_set() or state["status"] not in ("running","completed"): return
                    try: fail("budget_exhausted","smoke budget exhausted; no next stage",force=True)
                    finally: os._exit(2)
    progress("start_CPU",0); monitor=threading.Thread(target=watchdog,daemon=True); monitor.start()
    try:
        result=execute(args,out,progress)
        with lock:
            if time.monotonic()-started>=args.wall_seconds:
                fail("budget_exhausted","budget exhausted before final commit"); return 2
            result.update(elapsed_seconds=time.monotonic()-started,wall_seconds=args.wall_seconds)
            write_json(out/"summary.json",result,exclusive=True); progress("finished_N7_A",1,"completed",completed=True,smoke_passed=True)
            if time.monotonic()-started>=args.wall_seconds:
                fail("budget_exhausted","budget exhausted during final status writes",force=True); return 2
            success_verified.set()
        return 0
    except Exception as error:
        detail=traceback.format_exc()
        with lock: state["traceback"]=detail
        print(detail,file=sys.stderr,flush=True)
        fail("failed",type(error).__name__+": "+str(error),force=True); return 1
    finally:
        done.set(); monitor.join(timeout=1)


if __name__=="__main__": sys.exit(main())
