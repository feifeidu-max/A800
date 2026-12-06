#!/usr/bin/env python3
"""N5-A one no-GT Point-SAM forward; official source stays unchanged.
Private runtime/extension imports use scoped sys.path; no sys.modules/env patches.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import threading
import time
import numpy as np

PREPARE_SHA="1ec55066d00e5cc4c9806ec192f8e17c2da5425487e9d493794a80d5240fe6dd"
WEIGHT_SHA="bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2"
WEIGHT_BYTES=1244245632
REVISION="fb2cd5cd8047e3681491d82fc41b880a9a914fc8"
DEPENDENCY_COMMIT="235ecf60497271136f5552cb45bb7cf75ab1cb09"
DEV_SHA="329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
SCENE,N_POINTS,SAMPLE_POINTS,SEED="scene0392_00",237895,10000,20261107
GEOMETRY_SHA={"coord":"ad577c6bd078664d13c0e26a5e8054188b936ac1eda17b370983da241ed9f2c6",
              "color":"d605b5ca2cee38116c9f68de8e19a250956b52d96bf7e7edfc2dc09c3a34ae50"}
MODEL_CONFIG=dict(transformer=dict(model_name="eva02_large_patch14_448",pretrained=False,embed_dim=1024,depth=24,num_heads=16),
    patch_embed=dict(in_channels=6,out_channels=512,num_patches=1024,patch_size=256),
    pc_encoder=dict(embed_dim=256),mask_encoder=dict(embed_dim=256),
    two_way_transformer=dict(depth=2,embedding_dim=256,num_heads=8,mlp_dim=2048),
    mask_decoder=dict(transformer_dim=256),point_cloud_sam=dict(prompt_iters=5))


def require(ok,message):
    if not ok: raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()


def trusted_prepare():
    path=Path(__file__).with_name("prepare_runtime.py")
    require(sha(path)==PREPARE_SHA,"prepare helper SHA changed")
    spec=importlib.util.spec_from_file_location("_pointsam_prepare",path)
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
    with Path(path).open("xb") as f: np.savez(f,**arrays)
    return sha(path)


def array_sha(x):
    a=np.ascontiguousarray(x); h=hashlib.sha256()
    h.update(json.dumps([str(a.dtype),list(a.shape)]).encode()); h.update(a.tobytes())
    return h.hexdigest()


def validate_assets(runtime,dependency,bind):
    meta=p.read_json(p.inside(runtime,"runtime_manifest.json")); bind(runtime/"runtime_manifest.json")
    require(meta["status"]=="completed" and meta["source_commit"]==p.COMMIT and meta["source_receipt_sha256"]==p.RECEIPT_SHA and meta["archive_sha256"]==p.ARCHIVE_SHA,"runtime identity")
    require(set(meta["files"])==set(p.RUNTIME_SHA),"runtime field whitelist")
    actual={q.relative_to(runtime).as_posix() for q in runtime.rglob("*") if q.is_file()}
    require(actual==set(p.RUNTIME_SHA)|{"runtime_manifest.json"},"unexpected runtime file")
    for name,expected in p.RUNTIME_SHA.items():
        row=meta["files"][name]
        require(row["runtime_sha256"]==expected and row["original_sha256"]==p.SOURCE_SHA[name],"compatibility edit mismatch")
        bind(p.inside(runtime,name),expected)
    depfile=p.inside(dependency,"dependency_manifest.json"); bind(depfile); dep=p.read_json(depfile)
    require(dep["status"]=="completed" and dep["source_commit"]==DEPENDENCY_COMMIT,"private dependency not completed/pinned")
    actual={q.relative_to(dependency).as_posix() for q in (dependency/"torkit3d").rglob("*") if q.is_file() and (q.suffix==".py" or q.name.startswith("_C") and q.suffix==".so")}
    require(set(dep["files"])==actual and any(name.startswith("torkit3d/_C") and name.endswith(".so") for name in actual),"private dependency exact .py/_C.so whitelist")
    require(not list((dependency/"torkit3d").rglob("*.pyc")),"unverified dependency bytecode")
    for name,digest in dep["files"].items(): bind(p.inside(dependency,name),digest)
    return meta,dep


def sample_and_prompt(coord,prob,point_id,color,sample_size=SAMPLE_POINTS):
    n=len(coord)
    require(coord.shape==(n,3) and color.shape==(n,3) and prob.shape==(n,57) and np.array_equal(point_id,np.arange(n)),"raw point/array identity")
    require(all(np.isfinite(a).all() for a in (coord,prob,color)),"nonfinite input")
    require(np.all((prob>=0)&(prob<=1)) and np.allclose(prob.sum(1),1,rtol=0,atol=1e-5),"p0 must be probabilities, no softmax")
    require(np.all((color>=0)&(color<=255)),"raw RGB outside [0,255]")
    require(n>=sample_size,"not enough original points")
    selected=np.sort(np.random.default_rng(SEED).choice(n,sample_size,replace=False))
    xyz=coord[selected].astype(np.float32,copy=True); rgb=color[selected].astype(np.float32,copy=True)/255.
    source=prob[selected]; top=source.argmax(1)
    cls=int(np.bincount(top,minlength=57).argmax())
    positives=np.flatnonzero(top==cls); pos=int(positives[np.argmax(source[positives,cls])])
    negatives=np.flatnonzero(top!=cls); require(len(negatives)>0,"fixed sampled input has no negative prompt")
    distance=np.sum((xyz[negatives].astype(np.float64)-xyz[pos].astype(np.float64))**2,axis=1)
    neg=int(negatives[np.argmin(distance)])
    center=xyz.mean(0); shifted=xyz-center; radius=float(np.linalg.norm(shifted,axis=1).max())
    require(np.isfinite(radius) and radius>1e-12,"degenerate sample radius")
    normalized=shifted/radius
    prompts=np.array([pos,neg],dtype=np.int64)
    arrays=dict(point_id=point_id[selected],coord=normalized,color=rgb,source_prob=source,
                prompt_sample_index=prompts,prompt_point_id=point_id[selected[prompts]],
                prompt_coords=normalized[prompts],prompt_labels=np.array([1,0],dtype=np.int64))
    record=dict(seed=SEED,original_points=n,sample_points=sample_size,coverage_fraction=sample_size/n,
        class_id=cls,class_argmax_counts=np.bincount(top,minlength=57).tolist(),positive_sample_index=pos,negative_sample_index=neg,
        positive_original_point_id=int(point_id[selected[pos]]),negative_original_point_id=int(point_id[selected[neg]]),
        positive_probability=float(source[pos,cls]),negative_distance=float(np.sqrt(distance.min())),
        center=center.tolist(),radius=radius,coord_range=[float(normalized.min()),float(normalized.max())],
        raw_color_range=[float(color.min()),float(color.max())],color_range=[float(rgb.min()),float(rgb.max())],
        numeric_prompt_convention="1 foreground/positive, 0 background/negative, positive then negative",query_GT_used=False,
        array_sha256={k:array_sha(v) for k,v in arrays.items()})
    return arrays,record


def load_input(dev,data,bind):
    runfile=p.inside(dev,"run.json"); bind(runfile,DEV_SHA); run=p.read_json(runfile)
    require(run["status"]=="completed" and run["identity"]["partition"]=="development" and run["identity"]["split"]=="train","fixed train dev required")
    commitfile=p.inside(dev,f"scenes/{SCENE}/commit.json"); bind(commitfile,run["scene_commit_sha256"][SCENE]); commit=p.read_json(commitfile)
    require(commit["scene"]==SCENE and commit["status"]=="committed" and commit["identity_sha256"]==run["identity_sha256"] and commit["n_points"]==N_POINTS,"scene commit identity")
    queryfile=p.inside(dev,f"scenes/{SCENE}/query.npz"); bind(queryfile,commit["files"]["query.npz"])
    with np.load(queryfile,allow_pickle=False) as f:
        require(set(f.files)=={"coord","prob","point_id","feat"},"query field whitelist")
        query={k:f[k] for k in ("coord","prob","point_id")}
    raw={}
    for name,digest in GEOMETRY_SHA.items():
        path=p.inside(data,f"train/{SCENE}/{name}.npy")
        matches=[value for key,value in run["identity"]["query_input_sha256"].items() if Path(key).resolve()==path]
        require(matches==[digest],"geometry not bound to frozen source run")
        bind(path,digest); raw[name]=np.load(path,allow_pickle=False)
    require(raw["coord"].dtype==query["coord"].dtype and raw["coord"].shape==query["coord"].shape and raw["coord"].tobytes()==query["coord"].tobytes(),"raw/cache full coordinate mismatch")
    require(len(raw["coord"])==N_POINTS,"fixed full-scene point count")
    return sample_and_prompt(query["coord"],query["prob"],query["point_id"],raw["color"])


@contextmanager
def private_import_paths(runtime,dependency):
    require(not any(name in sys.modules for name in ("pc_sam","torkit3d")),"private package already imported")
    original=list(sys.path); original_bytecode=sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode=True
        sys.path[:0]=[str(runtime),str(dependency)]
        yield
    finally:
        sys.path[:]=original; sys.dont_write_bytecode=original_bytecode


@contextmanager
def seeded(torch):
    py,numpy=random.getstate(),np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0]):
            random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
            yield
    finally:
        random.setstate(py); np.random.set_state(numpy)


def build_model():
    import timm
    from pc_sam.model.pc_encoder import PatchEmbed,PointCloudEncoder
    from pc_sam.model.prompt_encoder import MaskEncoder
    from pc_sam.model.transformer import TwoWayTransformer
    from pc_sam.model.mask_decoder import MaskDecoder
    from pc_sam.model.pc_sam import PointCloudSAM
    require(timm.__version__=="1.0.27","fixed timm version required")
    transformer=timm.create_model("eva02_large_patch14_448",pretrained=False)
    require(transformer.embed_dim==1024 and len(transformer.blocks)==24 and transformer.blocks[0].attn.num_heads==16,"EVA02-large architecture differs")
    encoder=PointCloudEncoder(PatchEmbed(**MODEL_CONFIG["patch_embed"]),transformer,**MODEL_CONFIG["pc_encoder"])
    decoder=MaskDecoder(transformer=TwoWayTransformer(**MODEL_CONFIG["two_way_transformer"]),**MODEL_CONFIG["mask_decoder"])
    return PointCloudSAM(pc_encoder=encoder,mask_encoder=MaskEncoder(**MODEL_CONFIG["mask_encoder"]),mask_decoder=decoder,**MODEL_CONFIG["point_cloud_sam"])


def tensor_fingerprint(model):
    result={}; total=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        a=value.detach().cpu().contiguous().numpy(); row=dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(a.tobytes()).hexdigest())
        result[key]=row; total.update(json.dumps([key,row],sort_keys=True).encode())
    return dict(sha256=total.hexdigest(),tensors=result)


def compare_key_shapes(expected,actual):
    require(set(expected)==set(actual),"strict state keys mismatch")
    require(all(tuple(expected[k])==tuple(actual[k]) for k in expected),"strict state shapes mismatch")


def strict_load(model,path):
    from safetensors import safe_open
    from safetensors.torch import load_model
    expected={k:tuple(v.shape) for k,v in model.state_dict().items()}
    with safe_open(str(path),framework="pt",device="cpu") as f:
        actual={key:tuple(f.get_slice(key).get_shape()) for key in f.keys()}
    compare_key_shapes(expected,actual)
    missing,unexpected=load_model(model,str(path),strict=True,device="cpu")
    require(not missing and not unexpected,"strict safetensors load returned unmatched keys")
    return dict(strict=True,key_count=len(expected),all_keys_shapes_match=True,missing=[],unexpected=[],
                key_shapes={k:list(v) for k,v in expected.items()})


def check_outputs(logits,quality,n):
    require(logits.shape==(1,1,n) and quality.shape==(1,1),"unexpected output shapes")
    require(np.isfinite(logits).all() and np.isfinite(quality).all(),"nonfinite Point-SAM output")
    return 1./(1.+np.exp(-np.clip(logits.astype(np.float64),-700.,700.)))


def execute(args,out,progress):
    runtime,dependency,dev,data=(Path(v).resolve() for v in (args.runtime_dir,args.dependency_dir,args.dev_dir,args.data_root))
    weight=Path(args.weight).resolve(); inputs={}
    def bind(path,expected=None):
        digest=sha(path); require(expected is None or digest==expected,"input SHA mismatch: "+str(path)); inputs[str(Path(path).resolve())]=digest
        return digest
    progress("verify_runtime_dependency_weight_inputs_CPU",0)
    rmeta,dmeta=validate_assets(runtime,dependency,bind)
    require(weight.stat().st_size==WEIGHT_BYTES,"weight size mismatch"); bind(weight,WEIGHT_SHA)
    runner={name:bind(Path(__file__).with_name(name)) for name in ("prepare_runtime.py","smoke_pointsam.py","test_smoke.py")}
    arrays,preprocess=load_input(dev,data,bind)
    artifacts={"inputs.npz":save_npz(out/"inputs.npz",**arrays),"preprocess.json":write_json(out/"preprocess.json",preprocess,exclusive=True)}
    prompts={k:preprocess[k] for k in ("class_id","positive_sample_index","negative_sample_index","positive_original_point_id","negative_original_point_id","positive_probability","negative_distance","numeric_prompt_convention")}
    artifacts["prompts.json"]=write_json(out/"prompts.json",prompts,exclusive=True)
    metadata=dict(scene=SCENE,seed=SEED,source_commit=p.COMMIT,weight_revision=REVISION,weight_sha256=WEIGHT_SHA,
        runtime_manifest=rmeta,dependency_manifest=dmeta,input_sha256=dict(inputs),runner_sha256=runner,model_config=MODEL_CONFIG,
        query_GT_read=False,source_model_loaded=False,not_accuracy_result=True,formal_eligible=False,method_success=False,unlock_locked_validation=False,
        layernorm="native original layers retained; no apex replacement; per-layer eps unchanged; no bitwise CUDA equivalence claim",
        coverage="sampled 10000/237895 original points only",forward_count=0)
    artifacts["input_identity.json"]=write_json(out/"input_identity.json",metadata,exclusive=True)
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="7","only GPU7 authorized")
    require(all(os.environ.get(k)=="4" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")),"dispatcher must set all CPU thread limits to 4")
    progress("import_private_runtime_GPU7",0)
    import torch
    from importlib import metadata as distribution
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,"one visible GPU required"); torch.cuda.set_device(0)
    gpu=subprocess.run(["nvidia-smi","--id=7","--query-gpu=index,uuid,name","--format=csv,noheader"],stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,text=True,timeout=10).stdout.strip().split(",")
    require(len(gpu)==3 and gpu[0].strip()=="7","GPU identity mismatch")
    versions=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__)
    for name in ("timm","torchvision","safetensors"):
        versions[name]=distribution.version(name)
    require(versions["timm"]=="1.0.27" and versions["safetensors"]=="0.5.3","fixed timm/safetensors versions required")
    artifacts["runtime.json"]=write_json(out/"runtime.json",dict(versions=versions,gpu_uuid=gpu[1].strip(),gpu_name=gpu[2].strip(),physical_gpu=7,cpu_threads=4),exclusive=True)
    with private_import_paths(runtime,dependency):
        with seeded(torch): model=build_model()
        for name,module in list(sys.modules.items()):
            if name=="pc_sam" or name.startswith("pc_sam.") or name=="torkit3d" or name.startswith("torkit3d."):
                file=Path(module.__file__).resolve(); root=runtime if name.startswith("pc_sam") else dependency
                require(root in file.parents,"import escaped private verified path")
                require(str(file) in inputs,"imported unverified file: "+str(file))
        require(not any(name=="apex" or name.startswith("apex.") for name in sys.modules),"apex unexpectedly imported")
        progress("strict_safetensors_load_CPU",0)
        load_record=strict_load(model,weight)
        model.eval(); model.requires_grad_(False)
        require(not any(m.training for m in model.modules()) and not any(v.requires_grad for v in model.parameters()),"model not frozen/eval")
        norms={name:dict(shape=list(m.normalized_shape),eps=m.eps,elementwise_affine=m.elementwise_affine,type=type(m).__module__+"."+type(m).__name__) for name,m in model.named_modules() if isinstance(m,torch.nn.LayerNorm)}
        load_record["layernorms"]=norms; artifacts["model_load.json"]=write_json(out/"model_load.json",load_record,exclusive=True)
        before=tensor_fingerprint(model); artifacts["model_before.json"]=write_json(out/"model_before.json",before,exclusive=True)
        torch.cuda.reset_peak_memory_stats(0); model=model.to("cuda:0")
        xyz=torch.from_numpy(arrays["coord"]).unsqueeze(0).to("cuda:0")
        rgb=torch.from_numpy(arrays["color"]).unsqueeze(0).to("cuda:0")
        prompt_xyz=torch.from_numpy(arrays["prompt_coords"]).unsqueeze(0).to("cuda:0")
        prompt_labels=torch.from_numpy(arrays["prompt_labels"]).unsqueeze(0).to("cuda:0")
        require(torch.cuda.current_device()==0 and torch.cuda.current_stream(0)==torch.cuda.default_stream(0),"official FPS requires current cuda:0 and default stream")
        require(xyz.shape[1]>=1024 and all(v.dtype==torch.float32 and v.is_contiguous() and bool(torch.isfinite(v).all()) for v in (xyz,rgb,prompt_xyz)),"FPS input must be finite contiguous float32")
        progress("official_predict_masks_GPU7",0)
        torch.cuda.synchronize(0); started=time.monotonic()
        with seeded(torch),torch.inference_mode():
            logits,quality=model.predict_masks(coords=xyz,features=rgb,prompt_coords=prompt_xyz,prompt_labels=prompt_labels,prompt_masks=None,multimask_output=False)
        torch.cuda.synchronize(0); forward=time.monotonic()-started
        logits,quality=logits.float().cpu().numpy(),quality.float().cpu().numpy(); sigmoid=check_outputs(logits,quality,SAMPLE_POINTS)
        after=tensor_fingerprint(model); require(before==after,"model state changed during forward")
        artifacts["model_after.json"]=write_json(out/"model_after.json",after,exclusive=True)
        artifacts["outputs.npz"]=save_npz(out/"outputs.npz",point_id=arrays["point_id"],logits=logits,quality_prediction=quality,
            sigmoid=sigmoid.astype(np.float32),mask_zero_threshold=logits>0,prompt_point_id=arrays["prompt_point_id"],prompt_labels=arrays["prompt_labels"])
        pos,neg=arrays["prompt_sample_index"]
        metadata.update(forward_count=1,forward_seconds=forward,model_unchanged=True,model_state_sha256=before["sha256"],
            logits_shape=list(logits.shape),quality_shape=list(quality.shape),sigmoid_range=[float(sigmoid.min()),float(sigmoid.max())],
            predicted_mask_points=int((logits>0).sum()),positive_prompt_logit=float(logits[0,0,pos]),negative_prompt_logit=float(logits[0,0,neg]),
            quality_prediction=float(quality[0,0]),quality_is_true_IoU=False,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(0),peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
            repeatability_tested=False,encoder_cache_reuse_tested=False,RNG_state_restored=True)
    progress("seal_saved_outputs_CPU",1)
    for path,expected in inputs.items(): require(sha(path)==expected,"input changed during smoke: "+path)
    seal=dict(artifacts=artifacts,input_sha256=inputs,runner_sha256=runner,query_GT_read=False,not_accuracy_result=True)
    seal_sha=write_json(out/"output_seal.json",seal,exclusive=True)
    metadata.update(status="completed",completed=True,smoke_passed=True,artifact_sha256=artifacts,output_seal_sha256=seal_sha)
    return metadata


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime-dir","dependency-dir","weight","dev-dir","data-root","out-dir"): parser.add_argument("--"+name,required=True)
    parser.add_argument("--wall-seconds",type=float,default=180.)
    args=parser.parse_args(argv); require(np.isfinite(args.wall_seconds) and 0<args.wall_seconds<=180,"budget must be in (0,180]")
    out=Path(args.out_dir).resolve()
    for name in (args.runtime_dir,args.dependency_dir,args.dev_dir,args.data_root,str(Path(args.weight).parent)):
        root=Path(name).resolve(); require(out!=root and root not in out.parents and out not in root.parents,"output must be isolated")
    out.mkdir(parents=True,exist_ok=True); require(not any(out.iterdir()),"OUT nonempty; no overwrite")
    lock=threading.RLock(); done=threading.Event(); success_verified=threading.Event(); started=time.monotonic()
    state=dict(status="running",phase="start_CPU",index=0,total=1,device="cuda:0",physical_gpu=7,cpu_threads=4,scene=SCENE,seed=SEED,
        pid=os.getpid(),wall_seconds=args.wall_seconds,completed=False,query_GT_read=False,method_success=False,formal_eligible=False,unlock_locked_validation=False)
    def progress(phase,index,status="running",**extra):
        with lock:
            state.update(phase=phase,index=index,status=status,elapsed_seconds=time.monotonic()-started,**extra)
            write_json(out/"run.json",state); write_json(out/"progress.json",state)
            print("[N5-A]",phase,index,"/1",status,flush=True)
    def fail(status,error,force=False):
        with lock:
            if state["status"]!="running" and not (force and state["status"]=="completed" and not success_verified.is_set()): return
            progress(state["phase"],state["index"],status,error=error,completed=False,smoke_passed=False)
            summary_path=out/"summary.json"
            exists=summary_path.exists()
            summary=p.read_json(summary_path) if exists else {}
            summary.update(state)
            write_json(summary_path,summary,exclusive=not exists)
    def watchdog():
        while not done.wait(.1):
            if time.monotonic()-started>=args.wall_seconds:
                with lock:
                    if success_verified.is_set() or state["status"] not in ("running","completed"): return
                    try: fail("budget_exhausted","180-second smoke budget exhausted; no automatic next stage",force=True)
                    finally: os._exit(2)
    progress("start_CPU",0); monitor=threading.Thread(target=watchdog,daemon=True); monitor.start()
    try:
        result=execute(args,out,progress)
        with lock:
            if time.monotonic()-started>=args.wall_seconds:
                fail("budget_exhausted","wall budget exhausted before final commit"); return 2
            result.update(elapsed_seconds=time.monotonic()-started,wall_seconds=args.wall_seconds)
            write_json(out/"summary.json",result,exclusive=True); progress("finished_N5_A",1,"completed",completed=True,smoke_passed=True)
            if time.monotonic()-started>=args.wall_seconds:
                fail("budget_exhausted","wall budget exhausted during final status writes",force=True); return 2
            success_verified.set()
        return 0
    except Exception as error:
        fail("failed",type(error).__name__+": "+str(error),force=True); return 1
    finally:
        done.set(); monitor.join(timeout=1)


if __name__=="__main__": sys.exit(main())
