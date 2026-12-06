#!/usr/bin/env python3
"""N5-B fixed seven-development-scene probe; all predictions precede base GT.
No model training, source forward, prompt tuning, or automatic following stage.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import numpy as np
from scipy.optimize import linear_sum_assignment

HELPER_SHA={"smoke_pointsam.py":"be782de27468cc53b84bc36c29e17ab1d68b3ad7ae419fb6ff71262d6be97765",
            "test_smoke.py":"c24cf0ad67caddd60125c3dc383716a02d1f69511b615adfcd5a346be754def5",
            "prepare_runtime.py":"1ec55066d00e5cc4c9806ec192f8e17c2da5425487e9d493794a80d5240fe6dd"}
SMOKE_SEAL_SHA="ad2155ac9b2f7dd7b7a3136d4da36a8587f61fbfcb297d586bcf944f745fce20"
MODEL_STATE_SHA="05ef23aacf9f87a46d82a597ae79597050ca4fb1bb9b57ecf036c9fa6ff9d637"
SCENES=("scene0392_00","scene0181_01","scene0276_00","scene0445_01","scene0336_01","scene0656_01","scene0617_00")
BRANCHES=("source","positive_only","negative_shuffled","geometry_pool","conditioned")
SAMPLE_SIZE,ANCHORS,BATCH=10000,32,4
OLD_STRONG=92.40153554657172
ROOT_FILES=("input_identity.json","runtime.json","model_load.json","model_before.json","model_after.json","equivalence.npz","equivalence.json")
SCENE_FILES=("sample.npz","prompts.npz","prompts.json","masks.npz","predictions.npz","record.json")
PARAMETERS=dict(sample_points=SAMPLE_SIZE,anchors=ANCHORS,prompt_batch_max=BATCH,seed_rule="first four SHA256 bytes big endian: 20261107|N5B|scene",
    branches=list(BRANCHES),model_threshold=0.,mask_class="float64 mean of full 57D p0, argmax smallest ID",
    overlap="maximum mean probability confidence; exact ties lowest prompt number",
    negative_assignment="maximum coordinate-changed legal assignment, then lexicographically minimum original negative ordinal permutation",
    equality=dict(atol=1e-5,rtol=1e-5,threshold_identical=True),old_strong_macro=OLD_STRONG,
    gates=dict(macro_gain_pp=.10,min_positive_scenes=5,min_changed_negatives_every_scene=16))


def require(ok,message):
    if not ok: raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()


def load_helper():
    root=Path(__file__).resolve().parent
    for name,digest in HELPER_SHA.items(): require(sha(root/name)==digest,"frozen A helper changed: "+name)
    spec=importlib.util.spec_from_file_location("_n5a_frozen_helper",root/"smoke_pointsam.py")
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


a=load_helper()


def load_npz(path,keys=None):
    with np.load(path,allow_pickle=False) as f:
        require(len(f.files)==len(set(f.files)),"duplicate NPZ keys")
        return {k:f[k] for k in (f.files if keys is None else keys)}


def seed_for(scene):
    return int.from_bytes(hashlib.sha256(("20261107|N5B|"+scene).encode()).digest()[:4],"big")


def expected_artifacts():
    return set(ROOT_FILES)|{f"scenes/{s}/{f}" for s in SCENES for f in SCENE_FILES}


@contextmanager
def seeded(torch,value):
    py,numpy=random.getstate(),np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0]):
            random.seed(value); np.random.seed(value); torch.manual_seed(value); torch.cuda.manual_seed_all(value)
            yield
    finally:
        random.setstate(py); np.random.set_state(numpy)


def fps_cells(coord,point_id,k=ANCHORS):
    xyz=np.asarray(coord,dtype=np.float64); n=len(xyz)
    require(xyz.shape==(n,3) and np.isfinite(xyz).all() and 0<k<=n and len(np.unique(point_id))==n,"anchor input schema")
    chosen=[]; used=np.zeros(n,dtype=bool); minimum=np.full(n,np.inf)
    current=int(np.argmin(point_id))
    for _ in range(k):
        chosen.append(current); used[current]=True
        minimum=np.minimum(minimum,np.sum((xyz-xyz[current])**2,axis=1)); minimum[used]=-np.inf
        if len(chosen)<k:
            options=np.flatnonzero(minimum==minimum.max()); current=int(options[np.argmin(point_id[options])])
    chosen=np.asarray(chosen,dtype=np.int64)
    distances=np.sum((xyz[:,None,:]-xyz[chosen][None,:,:])**2,axis=2)
    return chosen,distances.argmin(1).astype(np.int64)


def optimal_negative_permutation(negative_index,targets,source_class,coord):
    """Exact integer assignment, then lexicographic fixing; never random search."""
    negative_index=np.asarray(negative_index,dtype=np.int64); n=len(negative_index)
    legal=source_class[negative_index][None,:]!=targets[:,None]
    position=np.asarray(coord,dtype=np.float64)[negative_index]
    changed=np.any(position[:,None,:]!=position[None,:,:],axis=2)
    require(np.all(np.diag(legal)),"identity negative permutation must be legal")
    def optimum(rows,cols):
        if not rows: return 0
        allowed=legal[np.ix_(rows,cols)]; reward=changed[np.ix_(rows,cols)]
        rr,cc=linear_sum_assignment(np.where(allowed,-reward.astype(np.int64),1000000))
        if not np.all(allowed[rr,cc]): return None
        return int(reward[rr,cc].sum())
    maximum=optimum(list(range(n)),list(range(n))); require(maximum is not None,"no legal negative assignment")
    remaining=list(range(n)); selected=[]; achieved=0
    for row in range(n):
        for col in remaining:
            if not legal[row,col]: continue
            cols=[v for v in remaining if v!=col]
            suffix=optimum(list(range(row+1,n)),cols)
            if suffix is not None and achieved+int(changed[row,col])+suffix==maximum:
                selected.append(col); remaining.remove(col); achieved+=int(changed[row,col]); break
        else: raise ValueError("lexicographic assignment failed")
    permutation=np.asarray(selected,dtype=np.int64)
    require(len(np.unique(permutation))==n and np.all(legal[np.arange(n),permutation]) and achieved==maximum,"invalid negative permutation result")
    return permutation,dict(maximum_changed=maximum,actual_changed=achieved,changed_by_prompt=changed[np.arange(n),permutation].tolist(),
                            identifiable=achieved>=16,optimization="exact maximum then lexicographic minimum",legal_assignment=True)


def make_prompts(coord,prob,point_id,k=ANCHORS):
    anchor,cell=fps_cells(coord,point_id,k); top=prob.argmax(1); target=top[anchor]
    positive=[]; negative=[]; xyz=np.asarray(coord,dtype=np.float64)
    for j,c in enumerate(target):
        candidates=np.flatnonzero((cell==j)&(top==c)); require(len(candidates)>0,"geometric cell has no target positive")
        winners=candidates[prob[candidates,c]==prob[candidates,c].max()]
        pos=int(winners[np.argmin(point_id[winners])]); positive.append(pos)
        options=np.flatnonzero(top!=c); require(len(options)>0,"fixed prompt protocol has no legal negative")
        distance=np.sum((xyz[options]-xyz[pos])**2,axis=1)
        near=options[distance==distance.min()]; negative.append(int(near[np.argmin(point_id[near])]))
    positive,negative=np.asarray(positive,dtype=np.int64),np.asarray(negative,dtype=np.int64)
    permutation,report=optimal_negative_permutation(negative,target,top,xyz)
    return dict(anchor_index=anchor,cell_index=cell,target_class=target,positive_index=positive,negative_index=negative,
                negative_permutation=permutation,shuffled_negative_index=negative[permutation]),report


def sample_scene(scene,query,color,size=SAMPLE_SIZE,k=ANCHORS):
    coord,prob,ids=(query[key] for key in ("coord","prob","point_id")); n=len(coord)
    require(coord.shape==(n,3) and color.shape==(n,3) and prob.shape==(n,57) and np.array_equal(ids,np.arange(n)),"raw input identity")
    require(all(np.isfinite(v).all() for v in (coord,prob,color)) and np.all((color>=0)&(color<=255)),"raw finite/color range")
    require(np.all((prob>=0)&(prob<=1)) and np.allclose(prob.sum(1),1,rtol=0,atol=1e-5),"p0 probability simplex")
    require(n>=size,"fixed sample exceeds scene")
    sample=np.sort(np.random.default_rng(seed_for(scene)).choice(n,size,replace=False))
    raw=coord[sample].copy(); xyz=raw.astype(np.float32,copy=True); center=xyz.mean(0); xyz-=center
    radius=float(np.linalg.norm(xyz,axis=1).max()); require(radius>1e-12 and np.isfinite(radius),"degenerate sample radius")
    xyz/=radius
    prompts,shuffle=make_prompts(raw,prob[sample],ids[sample],k)
    arrays=dict(point_id=ids[sample],raw_coord=raw,coord=xyz,color=color[sample].astype(np.float32)/255.,source_prob=prob[sample])
    info=dict(scene=scene,seed=seed_for(scene),raw_points=n,sample_points=size,coverage_fraction=size/n,center=center.tolist(),radius=radius,
              shuffle=shuffle,query_GT_used=False,array_sha256={key:a.array_sha(v) for key,v in arrays.items()})
    return arrays,prompts,info


def assign_masks(masks,prob,source_prediction):
    masks=np.asarray(masks,dtype=bool); require(masks.ndim==2 and masks.shape[1]==len(prob),"mask domain")
    prediction=np.array(source_prediction,copy=True); owner=np.full(len(prob),-1,dtype=np.int16)
    best=np.full(len(prob),-np.inf); classes=np.full(len(masks),-1,dtype=np.int16); confidence=np.full(len(masks),-1.,dtype=np.float64)
    counts=masks.sum(1)
    for j,mask in enumerate(masks):
        if not counts[j]: continue
        mean=np.asarray(prob[mask],dtype=np.float64).mean(0); classes[j]=int(mean.argmax()); confidence[j]=float(mean[classes[j]])
        select=mask&(confidence[j]>best)  # Equal confidence keeps earlier prompt ordinal.
        prediction[select]=classes[j]; owner[select]=j; best[select]=confidence[j]
    return prediction,dict(mask_class=classes,mask_confidence=confidence,mask_points=counts,owner_prompt=owner)


def encode_scene(model,xyz,rgb):
    from pc_sam.model.mask_decoder import AuxInputs
    embeddings,patches=model.pc_encoder(xyz,rgb)
    centers=patches["centers"]
    return dict(embeddings=embeddings,patches=patches,pc_pe=model.point_encoder.pe_layer(centers),xyz=xyz,rgb=rgb,
                aux=AuxInputs(coords=xyz,features=rgb,centers=centers))


def decode_cached(torch,model,cache,prompt_xyz,prompt_labels):
    require(1<=prompt_xyz.shape[0]<=BATCH,"decode batch exceeds fixed maximum four")
    sparse=model.point_encoder(prompt_xyz,prompt_labels)
    dense=model.mask_encoder(None,cache["xyz"],cache["patches"]["centers"],cache["patches"]["knn_idx"])
    dense=torch.repeat_interleave(dense,sparse.shape[0]//dense.shape[0],dim=0)
    return model.mask_decoder(cache["embeddings"],cache["pc_pe"],sparse,dense,aux_inputs=cache["aux"],multimask_output=False)


def compare_equivalence(official_logits,cached_logits,official_quality,cached_quality):
    require(official_logits.shape==cached_logits.shape and official_quality.shape==cached_quality.shape,"equivalence shape mismatch")
    require(all(np.isfinite(x).all() for x in (official_logits,cached_logits,official_quality,cached_quality)),"nonfinite equivalence output")
    close=bool(np.allclose(official_logits,cached_logits,atol=1e-5,rtol=1e-5))
    quality=bool(np.allclose(official_quality,cached_quality,atol=1e-5,rtol=1e-5))
    threshold=bool(np.array_equal(official_logits>0,cached_logits>0))
    report=dict(passed=close and quality and threshold,logits_allclose=close,quality_allclose=quality,threshold_identical=threshold,
                logits_max_abs_error=float(np.max(np.abs(official_logits-cached_logits))),atol=1e-5,rtol=1e-5,GT_used=False)
    return report


def smoke_binding(smoke,bind):
    sealpath=a.p.inside(smoke,"output_seal.json"); bind(sealpath,SMOKE_SEAL_SHA); seal=a.p.read_json(sealpath)
    require(seal["query_GT_read"] is False,"A smoke seal permits GT")
    expected={"inputs.npz","preprocess.json","prompts.json","input_identity.json","runtime.json","model_load.json","model_before.json","model_after.json","outputs.npz"}
    require(set(seal["artifacts"])==expected,"fixed A artifact set mismatch")
    for name,digest in seal["artifacts"].items(): bind(a.p.inside(smoke,name),digest)
    summarypath=a.p.inside(smoke,"summary.json"); bind(summarypath); summary=a.p.read_json(summarypath)
    require(summary["status"]=="completed" and summary["smoke_passed"] is True and summary["output_seal_sha256"]==SMOKE_SEAL_SHA and summary["model_state_sha256"]==MODEL_STATE_SHA,"A success precondition not met")
    inputs=load_npz(smoke/"inputs.npz")
    require(inputs["coord"].shape==(SAMPLE_SIZE,3) and inputs["color"].shape==(SAMPLE_SIZE,3) and np.array_equal(inputs["prompt_labels"],[1,0]),"fixed A prompt/input schema")
    require(np.array_equal(inputs["prompt_coords"],inputs["coord"][inputs["prompt_sample_index"]]),"A prompt coordinate mapping")
    return inputs,seal


def load_scene(dev,data,run,scene,bind):
    require(scene in SCENES,"scene outside fixed seven")
    commitfile=a.p.inside(dev,f"scenes/{scene}/commit.json"); bind(commitfile,run["scene_commit_sha256"][scene]); commit=a.p.read_json(commitfile)
    require(commit["scene"]==scene and commit["status"]=="committed" and commit["identity_sha256"]==run["identity_sha256"],"scene identity mismatch")
    queryfile=a.p.inside(dev,f"scenes/{scene}/query.npz"); bind(queryfile,commit["files"]["query.npz"])
    with np.load(queryfile,allow_pickle=False) as f:
        require(set(f.files)=={"coord","prob","point_id","feat"},"query field whitelist")
        query={key:f[key] for key in ("coord","prob","point_id")}
    raw={}
    for name in ("coord","color"):
        path=a.p.inside(data,f"train/{scene}/{name}.npy")
        expected=[v for k,v in run["identity"]["query_input_sha256"].items() if Path(k).resolve()==path]
        require(len(expected)==1,"geometry input identity absent/ambiguous"); bind(path,expected[0]); raw[name]=np.load(path,allow_pickle=False)
    require(raw["coord"].shape==query["coord"].shape and raw["coord"].dtype==query["coord"].dtype and raw["coord"].tobytes()==query["coord"].tobytes(),"full raw/cache coordinate identity")
    require(len(query["point_id"])==commit["n_points"],"full original point count")
    return query,raw["color"],commit


def confusion(target,predictions):
    require(target.ndim==1 and target.dtype.kind in "iu" and np.all((target>=-1)&(target<12)),"only authorized base target labels")
    require(predictions.ndim==2 and predictions.shape[1]==len(target) and predictions.dtype.kind in "iu" and np.all((predictions>=0)&(predictions<57)),"prediction class/shape")
    valid=target>=0; y=target[valid].astype(np.int64)
    return np.asarray([np.bincount(y*57+row[valid],minlength=57*57).reshape(57,57) for row in predictions])


def changes(target,predictions):
    valid=target>=0; y=target[valid]; pp=predictions[:,valid]
    result=np.zeros((5,5,3,12),dtype=np.int64)
    for ref in range(5):
        for i in range(5):
            masks=((pp[ref]!=y)&(pp[i]==y),(pp[ref]==y)&(pp[i]!=y),(pp[ref]!=y)&(pp[i]!=y)&(pp[ref]!=pp[i]))
            for j,mask in enumerate(masks): result[ref,i,j]=np.bincount(y[mask],minlength=12)
    return result


def metrics(cm):
    hit=np.diag(cm)[:12]; target,pred=cm.sum(1),cm.sum(0); union=target[:12]+pred[:12]-hit
    iou=np.divide(100.*hit,union,out=np.zeros(12),where=union>0)
    return dict(macro_iou=float(iou.mean()),class_iou=iou.tolist(),target_counts=target[:12].tolist(),prediction_counts=pred.tolist(),classes_present=bool(np.all(target[:12]>0)))


def summarize(cms,pair_changes,sample_cms,records):
    pooled=cms.sum(0); main=4; stats=[metrics(cm) for cm in pooled]
    best=min(range(4),key=lambda i:(-stats[i]["macro_iou"],i))
    delta=stats[main]["macro_iou"]-stats[best]["macro_iou"]
    current=pair_changes[:,best,main]; net=current[:,0].sum(1)-current[:,1].sum(1)
    shuffled_distinct=any(records[s]["main_vs_shuffle_changed_points"]>0 for s in SCENES)
    pool_distinct=any(records[s]["main_vs_geometry_changed_points"]>0 for s in SCENES)
    gates=dict(base_classes_present=stats[0]["classes_present"],macro_gain_at_least_010pp=delta>=.10,
        cumulative_net_positive=int(net.sum())>0,at_least_five_positive_scenes=int((net>0).sum())>=5,
        every_shuffle_at_least16=all(records[s]["shuffle"]["actual_changed"]>=16 for s in SCENES),
        main_not_identical_to_shuffle=shuffled_distinct,main_not_identical_to_geometry_pool=pool_distinct,
        not_below_old_strong=stats[main]["macro_iou"]>=OLD_STRONG)
    rows=[]
    for i,branch in enumerate(BRANCHES):
        rows.append(dict(branch=branch,**stats[i],cm=pooled[i].tolist(),sample_only_diagnostic=metrics(sample_cms.sum(0)[i]),
            class_corrected_vs_source=pair_changes[:,0,i,0].sum(0).tolist(),class_damaged_vs_source=pair_changes[:,0,i,1].sum(0).tolist(),
            per_scene={s:dict(**metrics(cms[j,i]),corrected_vs_source=pair_changes[j,0,i,0].tolist(),damaged_vs_source=pair_changes[j,0,i,1].tolist(),
                              changed_wrong_to_wrong_vs_source=pair_changes[j,0,i,2].tolist(),sample_only=metrics(sample_cms[j,i])) for j,s in enumerate(SCENES)}))
    return dict(decision="continue_conditional" if all(gates.values()) else "stop",gates=gates,results=rows,best_control=BRANCHES[best],best_control_index=best,
        main_comparison=dict(macro_gain_pp=delta,net_corrected=int(net.sum()),corrected=int(current[:,0].sum()),damaged=int(current[:,1].sum()),
            positive_net_scenes=int((net>0).sum()),class_corrected=current[:,0].sum(0).tolist(),class_damaged=current[:,1].sum(0).tolist(),
            class_changed_wrong_to_wrong=current[:,2].sum(0).tolist(),per_scene={s:dict(net_corrected=int(net[j]),corrected=int(current[j,0].sum()),damaged=int(current[j,1].sum()),
                macro_gain_pp=metrics(cms[j,main])["macro_iou"]-metrics(cms[j,best])["macro_iou"]) for j,s in enumerate(SCENES)}),old_strong_macro=OLD_STRONG)


def evaluate(out,dev,commits,records,artifacts,progress):
    sealpath=out/"prediction_seal.json"; require(sealpath.is_file(),"all seven scenes must be sealed before GT")
    seal=a.p.read_json(sealpath)
    require(seal["predictions_before_GT"] is True and seal["artifacts"]==artifacts and set(artifacts)==expected_artifacts(),"incomplete/extraneous global seal")
    for relative,digest in artifacts.items(): require(sha(a.p.inside(out,relative))==digest,"sealed artifact changed: "+relative)
    require(sha(dev/"run.json")==a.DEV_SHA,"dev root changed")
    cms=[]; pairs=[]; sampled=[]; targets={}
    for i,scene in enumerate(SCENES):
        progress("evaluate_authorized_base_GT_CPU",i,scene=scene)
        saved=load_npz(out/f"scenes/{scene}/predictions.npz")
        path=f"evaluator/targets_{scene}.npz"; require(set(commits[scene]["evaluator_files"])=={path},"evaluator whitelist")
        targetpath=a.p.inside(dev,path); targets[str(targetpath)]=sha(targetpath)
        require(targets[str(targetpath)]==commits[scene]["evaluator_files"][path],"target SHA mismatch")
        target=load_npz(targetpath)  # Only GT reader: after global exact-set seal and all artifact SHA checks.
        require(set(target)=={"point_id","target"} and np.array_equal(target["point_id"],saved["point_id"]),"GT raw point alignment")
        require(saved["predictions"].shape==(5,len(target["target"])),"five complete original-point predictions required")
        cm=confusion(target["target"],saved["predictions"])
        require(cm[0].sum(1)[:12].tolist()==commits[scene]["base_counts"],"base permissions/counts mismatch")
        cms.append(cm); pairs.append(changes(target["target"],saved["predictions"]))
        sample=saved["sample_point_id"]
        sampled.append(confusion(target["target"][sample],saved["predictions"][:,sample]))
    cms,pairs,sampled=np.asarray(cms),np.asarray(pairs),np.asarray(sampled)
    return summarize(cms,pairs,sampled,records),dict(cm=cms,pair_changes=pairs,sample_cm=sampled,scene=np.asarray(SCENES),branch=np.asarray(BRANCHES)),targets


def execute(args,out,progress,check):
    runtime,dependency,dev,data,smoke=(Path(v).resolve() for v in (args.runtime_dir,args.dependency_dir,args.dev_dir,args.data_root,args.smoke_dir))
    weight=Path(args.weight).resolve(); inputs={}; artifacts={}
    def bind(path,expected=None):
        check(); path=Path(path).resolve(); value=sha(path)
        require(expected is None or value==expected,"input SHA mismatch: "+str(path))
        require(str(path) not in inputs or inputs[str(path)]==value,"input changed during probe")
        inputs[str(path)]=value; check(); return value
    def put_json(name,value):
        path=out/name; path.parent.mkdir(parents=True,exist_ok=True); artifacts[name]=a.write_json(path,value,exclusive=True)
    def put_npz(name,values):
        path=out/name; path.parent.mkdir(parents=True,exist_ok=True); artifacts[name]=a.save_npz(path,**values)
    progress("verify_A_success_and_fixed_inputs_CPU",0)
    old_inputs,old_seal=smoke_binding(smoke,bind)
    rmeta,dmeta=a.validate_assets(runtime,dependency,bind)
    require(weight.stat().st_size==a.WEIGHT_BYTES,"fixed weight size"); bind(weight,a.WEIGHT_SHA)
    bind(dev/"run.json",a.DEV_SHA); run=a.p.read_json(dev/"run.json")
    require(run["status"]=="completed" and run["identity"]["partition"]=="development" and run["identity"]["split"]=="train" and tuple(r["scene"] for r in run["identity"]["scenes"])==SCENES,"fixed seven train development")
    for path,digest in list(inputs.items()):
        if Path(path)==weight or runtime in Path(path).parents or dependency in Path(path).parents:
            require(old_seal["input_sha256"].get(path)==digest,"resource differs from successful A")
    for name,digest in HELPER_SHA.items(): bind(Path(__file__).with_name(name),digest)
    source={name:bind(Path(__file__).with_name(name)) for name in ("run_probe.py","test_probe.py")}
    put_json("input_identity.json",dict(input_sha256=dict(inputs),source_sha256=source,helper_sha256=HELPER_SHA,parameters=PARAMETERS,
        runtime_manifest=rmeta,dependency_manifest=dmeta,model_config=a.MODEL_CONFIG,source_model_loaded=False,query_GT_read=False,
        same_resource_disclosure="32 masks per branch; one vs two tokens differ in FLOPs; actual branch decode times reported",
        pretrained_exposure="Point-SAM recipe includes ScanNet; release scene/class overlap not verified; repeated exposed development"))
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="7" and all(os.environ.get(k)=="4" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")),"dispatcher GPU7/CPU4 environment required")
    import torch
    from importlib import metadata as distribution
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,"one visible CUDA GPU required"); torch.cuda.set_device(0)
    gpu=subprocess.run(["nvidia-smi","--id=7","--query-gpu=index,uuid,name","--format=csv,noheader"],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=10).stdout.strip().split(",")
    require(len(gpu)==3 and gpu[0].strip()=="7","GPU7 identity")
    versions=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__)
    for name in ("timm","torchvision","safetensors"): versions[name]=distribution.version(name)
    require(versions["timm"]=="1.0.27" and versions["safetensors"]=="0.5.3","fixed runtime package versions")
    put_json("runtime.json",dict(versions=versions,gpu_uuid=gpu[1].strip(),physical_gpu=7,device="cuda:0",cpu_threads=4))
    def tensors(arrays):
        result=[torch.from_numpy(arrays[k]).unsqueeze(0).to("cuda:0") for k in ("coord","color")]
        require(all(t.dtype==torch.float32 and t.is_contiguous() and bool(torch.isfinite(t).all()) for t in result),"finite contiguous float32 geometry required")
        require(torch.cuda.current_device()==0 and torch.cuda.current_stream(0)==torch.cuda.default_stream(0),"official FPS requires default stream cuda:0")
        return result
    commits={}; records={}; mask_count=0
    with a.private_import_paths(runtime,dependency):
        with seeded(torch,a.SEED): model=a.build_model()
        for name,module in list(sys.modules.items()):
            if name=="pc_sam" or name.startswith("pc_sam.") or name=="torkit3d" or name.startswith("torkit3d."):
                file=Path(module.__file__).resolve(); root=runtime if name.startswith("pc_sam") else dependency
                require(root in file.parents and str(file) in inputs,"unverified private module import")
        require(not any(name=="apex" or name.startswith("apex.") for name in sys.modules),"apex unexpectedly imported")
        load_record=a.strict_load(model,weight); model.eval(); model.requires_grad_(False)
        load_record["native_LayerNorm_eps"]={name:m.eps for name,m in model.named_modules() if isinstance(m,torch.nn.LayerNorm)}
        put_json("model_load.json",load_record)
        before=a.tensor_fingerprint(model); require(before["sha256"]==MODEL_STATE_SHA,"A model state mismatch")
        put_json("model_before.json",before); torch.cuda.reset_peak_memory_stats(0); model=model.to("cuda:0")
        progress("verify_cached_decoder_equivalence_GPU7",0)
        xyz,rgb=tensors(old_inputs); px=torch.from_numpy(old_inputs["prompt_coords"]).unsqueeze(0).to("cuda:0"); pl=torch.from_numpy(old_inputs["prompt_labels"]).unsqueeze(0).to("cuda:0")
        with seeded(torch,a.SEED),torch.inference_mode():
            official=model.predict_masks(coords=xyz,features=rgb,prompt_coords=px,prompt_labels=pl,prompt_masks=None,multimask_output=False)
        with seeded(torch,a.SEED),torch.inference_mode():
            cached=encode_scene(model,xyz,rgb); split_output=decode_cached(torch,model,cached,px,pl)
        values=[t.float().cpu().numpy() for t in (official[0],split_output[0],official[1],split_output[1])]
        equivalence=compare_equivalence(*values)
        put_npz("equivalence.npz",dict(official_logits=values[0],cached_logits=values[1],official_quality=values[2],cached_quality=values[3],point_id=old_inputs["point_id"]))
        equivalence.update(A_seal_sha256=SMOKE_SEAL_SHA,A_seed=a.SEED,additional_encoder_forwards=2,query_GT_used=False)
        put_json("equivalence.json",equivalence)
        require(equivalence["passed"],"cached encoder/decoder differs from official; entire B invalid before GT")
        del cached,official,split_output,xyz,rgb,px,pl,old_inputs,values
        for si,scene in enumerate(SCENES):
            check(); progress("prepare_shared_scene_CPU",si,scene=scene)
            query,color,commit=load_scene(dev,data,run,scene,bind); commits[scene]=commit
            sample,prompts,record=sample_scene(scene,query,color)
            put_npz(f"scenes/{scene}/sample.npz",sample)
            prompt_arrays=dict(prompts,anchor_point_id=sample["point_id"][prompts["anchor_index"]],
                positive_point_id=sample["point_id"][prompts["positive_index"]],negative_point_id=sample["point_id"][prompts["negative_index"]],
                shuffled_negative_point_id=sample["point_id"][prompts["shuffled_negative_index"]])
            put_npz(f"scenes/{scene}/prompts.npz",prompt_arrays)
            put_json(f"scenes/{scene}/prompts.json",dict(shuffle=record["shuffle"],positive_label=1,negative_label=0,prompt_masks=None,multimask_output=False,seed=record["seed"]))
            full_source=query["prob"].argmax(1).astype(np.int16); predictions=np.repeat(full_source[None,:],5,axis=0)
            sample_source=full_source[sample["point_id"]]
            xyz,rgb=tensors(sample); torch.cuda.synchronize(0); start=time.monotonic()
            with seeded(torch,seed_for(scene)),torch.inference_mode(): cache=encode_scene(model,xyz,rgb)
            torch.cuda.synchronize(0); encode_seconds=time.monotonic()-start
            logits=np.empty((4,ANCHORS,SAMPLE_SIZE),dtype=np.float32); quality=np.empty((4,ANCHORS),dtype=np.float32)
            post={}; times={}
            with seeded(torch,seed_for(scene)),torch.inference_mode():
                for bi,branch in enumerate(BRANCHES[1:]):
                    positive=prompts["anchor_index"] if branch=="geometry_pool" else prompts["positive_index"]
                    negative=prompts["shuffled_negative_index"] if branch=="negative_shuffled" else prompts["negative_index"]
                    indices=positive[:,None] if branch in ("positive_only","geometry_pool") else np.column_stack((positive,negative))
                    labels=np.ones(indices.shape,dtype=np.int64)
                    if labels.shape[1]==2: labels[:,1]=0
                    torch.cuda.synchronize(0); began=time.monotonic()
                    for start in range(0,ANCHORS,BATCH):
                        check(); coords=torch.from_numpy(sample["coord"][indices[start:start+BATCH]]).to("cuda:0")
                        lab=torch.from_numpy(labels[start:start+BATCH]).to("cuda:0")
                        ll,qq=decode_cached(torch,model,cache,coords,lab)
                        require(tuple(ll.shape)==(len(coords),1,SAMPLE_SIZE) and tuple(qq.shape)==(len(coords),1),"fixed mask decode dimensions")
                        logits[bi,start:start+len(coords)]=ll[:,0].float().cpu().numpy(); quality[bi,start:start+len(coords)]=qq[:,0].float().cpu().numpy()
                        mask_count+=len(coords)
                        progress("decode_fixed_prompts_GPU7",si,scene=scene,branch=branch,branch_masks=min(start+BATCH,ANCHORS),branch_total=ANCHORS,mask_index=mask_count,mask_total=896)
                    torch.cuda.synchronize(0); times[branch]=time.monotonic()-began
                    require(np.isfinite(logits[bi]).all() and np.isfinite(quality[bi]).all(),"nonfinite decoded masks/quality")
                    sample_pred,info=assign_masks(logits[bi]>0,sample["source_prob"],sample_source)
                    predictions[bi+1,sample["point_id"]]=sample_pred
                    post[branch]={key:value.tolist() for key,value in info.items() if key!="owner_prompt"}
                    post[branch].update(covered_points=int(np.any(logits[bi]>0,axis=0).sum()),
                        target_mask_class_disagreements=int(np.sum((info["mask_class"]>=0)&(info["mask_class"]!=prompts["target_class"]))),
                        diagnostic_target="source class at common geometric anchor; never forced output class")
            outside=np.ones(len(full_source),dtype=bool); outside[sample["point_id"]]=False
            require(np.all(predictions[:,outside]==full_source[outside]),"branch changed points outside common sample")
            put_npz(f"scenes/{scene}/masks.npz",dict(logits=logits,masks=logits>0,quality_prediction=quality,point_id=sample["point_id"],branches=np.asarray(BRANCHES[1:])))
            put_npz(f"scenes/{scene}/predictions.npz",dict(point_id=query["point_id"],sample_point_id=sample["point_id"],predictions=predictions,branches=np.asarray(BRANCHES)))
            record.update(encode_seconds=encode_seconds,decode_seconds=times,postprocess=post,full_prediction_shape=list(predictions.shape),
                main_vs_shuffle_changed_points=int(np.sum(predictions[4]!=predictions[2])),main_vs_geometry_changed_points=int(np.sum(predictions[4]!=predictions[3])),
                source_query_sha256=commit["files"]["query.npz"],outside_sample_unchanged=True,quality_is_true_IoU=False)
            put_json(f"scenes/{scene}/record.json",record); records[scene]=record
            del query,color,sample,cache,xyz,rgb,logits,quality,predictions
        require(mask_count==896,"incomplete fixed mask budget")
        after=a.tensor_fingerprint(model); require(before==after,"model changed during seven-scene inference")
        require(not any(m.training for m in model.modules()) and not any(v.requires_grad for v in model.parameters()),"model unfrozen/train mode")
        put_json("model_after.json",after)
        peak=dict(allocated_bytes=torch.cuda.max_memory_allocated(0),reserved_bytes=torch.cuda.max_memory_reserved(0))
    require(set(artifacts)==expected_artifacts(),"missing outputs before global seal")
    for path,digest in list(inputs.items()): bind(path,digest)
    check(); seal=dict(predictions_before_GT=True,artifacts=dict(artifacts),input_sha256=dict(inputs),source_sha256=source,helper_sha256=HELPER_SHA,
        scenes=list(SCENES),branches=list(BRANCHES),parameters=PARAMETERS,decode_count=mask_count,model_unchanged=True,equivalence_passed=True)
    seal_sha=a.write_json(out/"prediction_seal.json",seal,exclusive=True)
    summary,evaluation,targets=evaluate(out,dev,commits,records,artifacts,progress); check()
    inputs.update(targets); put_npz("evaluation.npz",evaluation)
    summary.update(status="completed",completed=True,method_success=False,formal_eligible=False,unlock_locked_validation=False,
        source_sha256=source,helper_sha256=HELPER_SHA,input_sha256=inputs,artifact_sha256=artifacts,prediction_seal_sha256=seal_sha,
        parameters=PARAMETERS,model_unchanged=True,equivalence=equivalence,total_decoded_masks=896,main_stage_encoder_forwards=7,
        additional_equivalence_encoder_forwards=2,peak_memory=peak,scene_diagnostics=records,
        limitations=["Seven repeatedly exposed development scenes; authorized base GT only; no novel/HM claim.",
                     "32 mask outputs per external branch share resources but positive-only prompts use fewer tokens.",
                     "Only 10000 sampled points per scene may change; primary metric pools all original points.",
                     "No negative-point hard exclusion; model logits including positive values at negative clicks are preserved."])
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime-dir","dependency-dir","weight","dev-dir","data-root","smoke-dir","out-dir"): parser.add_argument("--"+name,required=True)
    parser.add_argument("--wall-seconds",type=float,default=900.)
    args=parser.parse_args(argv); require(np.isfinite(args.wall_seconds) and 0<args.wall_seconds<=900,"wall budget must be in (0,900]")
    out=Path(args.out_dir).resolve()
    for name in (args.runtime_dir,args.dependency_dir,args.dev_dir,args.data_root,args.smoke_dir,str(Path(args.weight).parent)):
        root=Path(name).resolve(); require(out!=root and root not in out.parents and out not in root.parents,"output must be isolated")
    out.mkdir(parents=True,exist_ok=True); require(not any(out.iterdir()),"OUT nonempty; refuse overwrite")
    lock=threading.RLock(); done=threading.Event(); success_verified=threading.Event(); started=time.monotonic()
    state=dict(status="running",phase="start_CPU",index=0,total=7,device="cuda:0",physical_gpu=7,cpu_threads=4,pid=os.getpid(),wall_seconds=args.wall_seconds,
               completed=False,method_success=False,formal_eligible=False,unlock_locked_validation=False)
    def check():
        if time.monotonic()-started>=args.wall_seconds: raise TimeoutError("N5-B 900-second total budget exhausted")
    def progress(phase,index,status="running",**extra):
        with lock:
            state.update(phase=phase,index=index,status=status,elapsed_seconds=time.monotonic()-started,**extra)
            a.write_json(out/"run.json",state); a.write_json(out/"progress.json",state)
            print("[N5-B]",phase,index,"/7",extra.get("scene",""),extra.get("branch",""),status,flush=True)
    def fail(status,error,force=False):
        with lock:
            if state["status"]!="running" and not (force and state["status"]=="completed" and not success_verified.is_set()): return
            progress(state["phase"],state["index"],status,error=error,completed=False,decision="incomplete")
            path=out/"summary.json"; exists=path.exists(); value=a.p.read_json(path) if exists else {}; value.update(state)
            a.write_json(path,value,exclusive=not exists)
    def watchdog():
        while not done.wait(.1):
            try: check()
            except TimeoutError as error:
                with lock:
                    if success_verified.is_set() or state["status"] not in ("running","completed"): return
                    try: fail("budget_exhausted",str(error),force=True)
                    finally: os._exit(2)
    progress("start_CPU",0); monitor=threading.Thread(target=watchdog,daemon=True); monitor.start()
    try:
        result=execute(args,out,progress,check)
        with lock:
            check(); result.update(elapsed_seconds=time.monotonic()-started,wall_seconds=args.wall_seconds)
            a.write_json(out/"summary.json",result,exclusive=True); progress("finished_N5_B",7,"completed",completed=True,decision=result["decision"])
            check(); success_verified.set()
        return 0
    except TimeoutError as error:
        fail("budget_exhausted",str(error),force=True); return 2
    except Exception as error:
        fail("failed",type(error).__name__+": "+str(error),force=True); return 1
    finally:
        done.set(); monitor.join(timeout=1)


if __name__=="__main__": sys.exit(main())
