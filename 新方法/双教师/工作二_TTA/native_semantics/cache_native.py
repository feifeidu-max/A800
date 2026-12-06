#!/usr/bin/env python3
"""N7-B native cache: one frozen encoder, 237 full scans, only support/donor rows.
No GT/label/probability access, no source encoder, no calibration, no resume.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
import traceback
import numpy as np

HELPER_SHA={"smoke_native.py":"398b0d7a11ea42c2eeac5d0c4e747dc0dd31c343f5178b425bf3b12685441355",
            "prepare_runtime.py":"b4539ec12a8bd5b702dfd9db049518abd173d84327b754710d19138724acb801",
            "test_smoke.py":"72631a3161f9353e33447cccafe0ba7bb62270c416458cb722f4416a882132f0"}
BANK_SHA="ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
CONTROL_SHA="0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
DATA_ROOT="/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200"
POINTS,SCANS,ROOMS=7135,237,191
SMOKE_AUDIT_SHA="1ba4cd990623c13d286c2970fb27c6121ef4a08334b73e17e7bb6b253b91629a"
SMOKE_SUMMARY_SHA="6f6b3fd09578bd0daf2344460c2e934cc0182b8bdfdd6c9a818953f1eea0341b"
SMOKE_SEAL_SHA="56716f50d4deedc44aaf922dd244b83c51d56585a0a64ad245e8709570bd05b6"
MODEL_STATE_SHA="31d91ba0ff6a644067834c42d9af8093476c8403ac91d6c6faf6dd7cd99e99ed"
IDENTITY_KEYS=("scene","point_id","coord")
OUTPUT_KEYS={"row_index","scene","point_id","coord","scores","shuffled_scores","donor_id"}
ROOT_FILES={"native_support.npz","input_identity.json","runtime.json","model_state.json","model_load.json","checkpoint_auxiliary.npz",
            "text_embeddings.npz","text_encoder.json","native_operator_smoke.npz","native_operator_smoke.json","native_cost.json"}
A_FILES={"inputs.npz","preprocess.json","native_operator_smoke.npz","native_operator_smoke.json","model_load.json","checkpoint_auxiliary.npz",
         "model_before.json","text_embeddings.npz","text_encoder.json","model_after.json","voxel_outputs.npz","outputs.npz","runtime.json","input_identity.json"}


def require(ok,message):
    if not ok: raise ValueError(message)


def sha(path):
    result=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""): result.update(block)
    return result.hexdigest()


def helper():
    root=Path(__file__).resolve().parent
    for name,digest in HELPER_SHA.items(): require(sha(root/name)==digest,"frozen A helper changed: "+name)
    spec=importlib.util.spec_from_file_location("_frozen_n7_smoke",root/"smoke_native.py")
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


h=helper()
read_json=h.p.read_json
write_json=h.write_json
save_npz=h.save_npz


def json_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def shuffle_seed(scene):
    return int.from_bytes(hashlib.sha256(("20261107|N7|fullscene_derangement|train|"+scene).encode("utf-8")).digest()[:8],"big")


def sattolo(scene,n):
    require(type(n) is int and n>=2,"Sattolo requires N>=2")
    seed=shuffle_seed(scene); rng=np.random.Generator(np.random.PCG64(seed)); permutation=np.arange(n,dtype=np.int64)
    for i in range(n-1,0,-1):
        j=int(rng.integers(0,i)); permutation[i],permutation[j]=permutation[j],permutation[i]
    require(np.array_equal(np.sort(permutation),np.arange(n)) and np.all(permutation!=np.arange(n)),"Sattolo must be bijective without fixed points")
    metadata=dict(raw_points=n,seed=seed,algorithm="Sattolo",bit_generator="PCG64",numpy_version=np.__version__,mapping_sha256=hashlib.sha256(permutation.tobytes()).hexdigest())
    return permutation,metadata


def read_bank_identity(path):
    with np.load(path,allow_pickle=False) as archive:
        require(len(archive.files)==6 and set(archive.files)=={"scene","point_id","coord","feat","label","patch"},"bank NPZ schema differs")
        return {key:archive[key] for key in IDENTITY_KEYS}


def plan_rows(memory,manifest,data):
    scans,ids,coord=(memory[k] for k in IDENTITY_KEYS)
    require(scans.shape==ids.shape==(POINTS,) and coord.shape==(POINTS,3),"bank identity shapes")
    require(scans.dtype.kind=="U" and ids.dtype==np.int64 and coord.dtype==np.float32 and np.isfinite(coord).all() and np.all(ids>=0),"bank identity dtype/range")
    require(all(re.fullmatch(r"scene[0-9]{4}_[0-9]{2}",str(s)) for s in scans),"invalid scene name")
    require(len(set(zip(scans.tolist(),ids.tolist())))==POINTS,"duplicate support raw points")
    scenes=sorted(np.unique(scans).tolist()); records={r["scene"]:r for r in manifest["scene_records"]}
    require(len(scenes)==SCANS and len({s[:9] for s in scenes})==ROOMS and set(scenes)==set(manifest["memory_scenes"])==set(records),"support scene inventory mismatch")
    rows=[]
    for scene in scenes:
        indices=np.flatnonzero(scans==scene); checks=records[scene]["checks"]; n=checks["raw_points"]
        require(type(n) is int and n>=2 and np.all(ids[indices]<n) and checks["point_id_is_raw_row"] is True,"scene raw point contract")
        rows.append(dict(scene=scene,raw_points=n,bank_rows=indices.tolist(),paths={key:str(h.p.inside(data,"train/"+scene+"/"+key+".npy")) for key in ("coord","color")}))
    return rows


def selected_identity(memory,row,coord):
    indices=np.asarray(row["bank_rows"],dtype=np.int64); ids=memory["point_id"][indices]
    require(coord.dtype==np.float32 and coord.shape==(row["raw_points"],3) and np.isfinite(coord).all(),"raw coordinate contract")
    require(np.all(memory["scene"][indices]==row["scene"]) and np.all(ids<len(coord)),"scan/point row identity")
    require(coord[ids].tobytes()==memory["coord"][indices].tobytes(),"bank/raw coordinates must be bitwise equal")
    return indices,ids


def payload(memory,row,coord,scores,shuffled,donor):
    indices,ids=selected_identity(memory,row,coord)
    require(scores.dtype==shuffled.dtype==np.float32 and scores.shape==shuffled.shape==(len(indices),57),"selected score shape/dtype")
    require(np.isfinite(scores).all() and np.isfinite(shuffled).all(),"nonfinite support/donor scores")
    require(donor.dtype==np.int64 and donor.shape==ids.shape and np.all((donor>=0)&(donor<row["raw_points"])) and np.all(donor!=ids) and len(np.unique(donor))==len(donor),"invalid negative-control donors")
    return dict(row_index=indices,scene=memory["scene"][indices].copy(),point_id=ids.copy(),coord=coord[ids].copy(),scores=scores.copy(),shuffled_scores=shuffled.copy(),donor_id=donor.copy())


def assemble(memory,parts):
    n=len(memory["point_id"]); written=np.zeros(n,dtype=bool)
    result=dict(row_index=np.arange(n,dtype=np.int64),**{k:v.copy() for k,v in memory.items()},scores=np.empty((n,57),dtype=np.float32),shuffled_scores=np.empty((n,57),dtype=np.float32),donor_id=np.empty(n,dtype=np.int64))
    for part in parts:
        require(set(part)==OUTPUT_KEYS,"scene payload field set")
        rows=part["row_index"]
        require(rows.dtype==np.int64 and rows.ndim==1 and len(rows)>0 and len(np.unique(rows))==len(rows) and np.all((rows>=0)&(rows<n)) and not written[rows].any(),"duplicate/out-of-range row assignment")
        for name in IDENTITY_KEYS:
            require(part[name].dtype==memory[name].dtype and part[name].tobytes()==memory[name][rows].tobytes(),"assembled row identity differs: "+name)
        for name in ("scores","shuffled_scores"):
            require(part[name].shape==(len(rows),57) and part[name].dtype==np.float32 and np.isfinite(part[name]).all(),"selected score contract")
            result[name][rows]=part[name]
        require(part["donor_id"].dtype==np.int64 and part["donor_id"].shape==rows.shape and np.all(part["donor_id"]!=part["point_id"]),"assembled donor contract")
        result["donor_id"][rows]=part["donor_id"]; written[rows]=True
    require(written.all(),"incomplete rows; calibration forbidden")
    return result


def expected_artifacts(scenes):
    return ROOT_FILES|{"scenes/"+s+"/"+f for s in scenes for f in ("native_rows.npz","commit.json")}


def smoke_gate(smoke,audit_path,runtime_meta,bind):
    pinned_audit=os.environ.get("N7_SMOKE_AUDIT_SHA256"); pinned_seal=os.environ.get("N7_SMOKE_OUTPUT_SEAL_SHA256")
    require(pinned_audit==SMOKE_AUDIT_SHA and pinned_seal==SMOKE_SEAL_SHA,"dispatcher must freeze successful A2 audit and output seal")
    bind(audit_path,pinned_audit); audit=read_json(audit_path)
    require(audit.get("passed") is True and Path(audit["smoke_out"]).resolve()==smoke,"smoke audit passed/path mismatch")
    require(audit["summary_sha256"]==SMOKE_SUMMARY_SHA,"audit must identify fixed successful A2 summary")
    summary_sha=bind(smoke/"summary.json",SMOKE_SUMMARY_SHA); summary=read_json(smoke/"summary.json")
    seal_sha=bind(smoke/"output_seal.json",pinned_seal)
    require(audit["output_seal_sha256"]==seal_sha and summary.get("output_seal_sha256")==seal_sha,"smoke audit/output seal mismatch")
    require(summary.get("status")=="completed" and summary.get("completed") is True and summary.get("smoke_passed") is True and summary.get("operator_smoke_passed") is True and summary.get("model_unchanged") is True,"smoke not successfully complete")
    require(summary.get("query_GT_read") is False and summary.get("source_p0_read") is False and summary.get("forward_count")==1 and summary.get("text_encode_count")==1,"smoke scope mismatch")
    seal=read_json(smoke/"output_seal.json")
    require(set(seal["artifacts"])==A_FILES and seal["artifacts"]==summary["artifact_sha256"],"smoke exact artifact set mismatch")
    for relative,digest in seal["artifacts"].items(): bind(h.p.inside(smoke,relative),digest)
    require(seal["runner_sha256"]==HELPER_SHA,"smoke used a different helper version")
    identity=read_json(smoke/"input_identity.json")
    require(identity["checkpoint_sha256"]==h.WEIGHT_SHA and identity["clip_sha256"]==h.CLIP_SHA and identity["runtime_manifest"]==runtime_meta and identity["model_config"]==h.MODEL_CONFIG and identity["adapter_config"]==h.ADAPTER_CONFIG,"smoke/current model/runtime mismatch")
    before=read_json(smoke/"model_before.json"); after=read_json(smoke/"model_after.json")
    require(before==after and before["sha256"]==summary["model_state_sha256"]==MODEL_STATE_SHA,"smoke model-state evidence mismatch")
    return dict(smoke_output_seal_sha256=seal_sha,smoke_audit_sha256=pinned_audit,smoke_summary_sha256=summary_sha,smoke_out=str(smoke),smoke_model_state_sha256=before["sha256"])


def execution_state(torch,cuda=True):
    state=np.random.get_state()
    rng=dict(python=json_sha(random.getstate()),numpy=json_sha([state[0],state[2],state[3],state[4]])+hashlib.sha256(state[1].tobytes()).hexdigest(),torch_cpu=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
    if cuda: rng["torch_cuda"]=hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest()
    backend=dict(cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,default_dtype=str(torch.get_default_dtype()),matmul_precision=torch.get_float32_matmul_precision(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    return dict(rng=rng,backend=backend)


def check_sequence_state(model_before,model_after,execution_before,execution_after):
    require(model_before==model_after,"native parameters/BN buffers changed between scenes")
    require(execution_before==execution_after,"native external RNG/backend state changed between scenes")


class Encoder:
    """Caller owns the verified private import scope. One model/text embedding per run."""
    def __init__(self,args,out,inputs,smoke_identity):
        require(os.environ.get("CUDA_VISIBLE_DEVICES")=="7","only GPU7 authorized")
        require(all(os.environ.get(k)=="4" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")),"dispatcher CPU4 required")
        require(not any(n=="pointcept" or n.startswith("pointcept.") for n in sys.modules),"source/native must run in separate processes")
        import torch
        from importlib import metadata as md
        require(sys.version_info[:2]==(3,8) and torch.__version__=="2.1.0+cu118" and md.version("spconv-cu118")=="2.3.6","fixed pointcept ABI required")
        self.torch=torch; torch.set_num_threads(4); torch.set_num_interop_threads(1)
        require(torch.cuda.is_available() and torch.cuda.device_count()==1,"one visible GPU required"); torch.cuda.set_device(0)
        gpu=subprocess.run(["nvidia-smi","--id=7","--query-gpu=index,uuid,name","--format=csv,noheader"],capture_output=True,text=True,check=True,timeout=10).stdout.strip().split(",")
        require(len(gpu)==3 and gpu[0].strip()=="7","GPU identity mismatch")
        self.runtime=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,spconv=md.version("spconv-cu118"),ftfy=md.version("ftfy"),regex=md.version("regex"),physical_gpu=7,gpu_uuid=gpu[1].strip(),cpu_threads=4,source_model_loaded=False)
        self.initial=execution_state(torch); started=time.monotonic(); torch.cuda.reset_peak_memory_stats(0)
        with h.seeded(torch):
            from pcseg.external_libs.softgroup_ops import ops
            from clip_tokenizer.simple_tokenizer import SimpleTokenizer
            self.ops=ops
            with torch.inference_mode(): operator,_=h.synthetic_native(torch,ops,out)
            write_json(out/"native_operator_smoke.json",operator,exclusive=True)
            checkpoint,loader=h.legacy_load(torch,args.weight)
            groups,load=h.checkpoint_allocation(checkpoint,read_json(args.asset_audit),torch)
            model=h.build_model(torch); h.load_groups(model,groups); model.eval(); model.requires_grad_(False)
            require(not any(m.training for m in model.modules()) and not any(v.requires_grad for v in model.parameters()),"native model must be frozen/eval")
            load["loader"]=loader
            load["batchnorm"]={n:dict(eps=m.eps,momentum=m.momentum) for n,m in model.named_modules() if isinstance(m,torch.nn.BatchNorm1d)}
            require(all(v==dict(eps=1e-4,momentum=.1) for v in load["batchnorm"].values()),"official BN differs")
            write_json(out/"model_load.json",load,exclusive=True)
            save_npz(out/"checkpoint_auxiliary.npz",**{k:v.numpy() for k,v in groups["auxiliary"].items()})
            self.before=h.fingerprint(model); require(self.before["sha256"]==smoke_identity["smoke_model_state_sha256"],"cache/smoke native model state differs")
            del checkpoint,groups
            labels=read_json(args.vocabulary)["ordered_labels"]; tokens=h.text_tokens(labels,SimpleTokenizer())
            self.text,text_record=h.encode_text(torch,args.clip_weight,tokens)
            with np.load(Path(args.smoke_dir)/"text_embeddings.npz",allow_pickle=False) as saved:
                require(saved["tokens"].dtype==tokens.dtype and saved["tokens"].tobytes()==tokens.tobytes() and saved["embeddings"].dtype==self.text.dtype and saved["embeddings"].tobytes()==self.text.tobytes(),"cache text embeddings/tokens differ from successful A")
            save_npz(out/"text_embeddings.npz",tokens=tokens,embeddings=self.text,labels=np.asarray(labels))
            write_json(out/"text_encoder.json",text_record,exclusive=True)
            self.model=model.to("cuda:0")
        check_sequence_state(self.before,h.fingerprint(self.model),self.initial,execution_state(torch))
        self.runtime["module_paths"]=h.verify_import_origins(Path(args.runtime_dir).resolve(),inputs)
        self.runtime["initial_execution_state"]=self.initial
        self.initialization_seconds=time.monotonic()-started
        self.text_sha=h.array_sha(self.text)

    def extract(self,raw,ids,donors):
        torch=self.torch; started=time.monotonic(); n=len(raw["coord"])
        require(h.array_sha(self.text)==self.text_sha,"resident text embeddings changed")
        check_sequence_state(self.before,h.fingerprint(self.model),self.initial,execution_state(torch))
        arrays,preprocess=h.preprocess(raw["coord"],raw["color"],np.arange(n,dtype=np.int64))
        torch.cuda.reset_peak_memory_stats(0); torch.cuda.synchronize(0); forward_start=time.monotonic()
        with h.seeded(torch),torch.inference_mode():
            voxel_features,voxel,index,rule,mapping=h.native_voxelize(torch,self.ops,arrays["grid"],arrays["features"])
            batch=dict(voxel_features=voxel_features,voxel_coords=torch.from_numpy(voxel).to("cuda:0"),spatial_shape=arrays["spatial_shape"].tolist(),batch_size=1)
            observed={}
            def capture(module,arguments,output): observed["indices"]=output.indices.detach().cpu().numpy()
            hook=self.model.backbone_3d.output_layer.register_forward_hook(capture)
            try:
                batch=self.model.backbone_3d(batch)
                require("indices" in observed and np.array_equal(observed["indices"],voxel),"backbone output voxel order changed")
                batch=self.model.adapter(batch)
            finally: hook.remove()
            features=batch["adapter_feats"].float().cpu().numpy()
        torch.cuda.synchronize(0); forward_seconds=time.monotonic()-forward_start
        require(features.shape==(len(voxel),512) and features.dtype==np.float32 and np.isfinite(features).all() and np.all(features>=0),"official adapter output differs")
        # Same full Mx512 @ 512x57 operation as A; restore only selected original IDs.
        selected_map=np.concatenate((index[ids],index[donors]))
        combined,_=h.full_scores(features,self.text,selected_map)
        after=h.fingerprint(self.model); check_sequence_state(self.before,after,self.initial,execution_state(torch))
        record=dict(raw_points=n,voxels=len(voxel),forward_count=1,forward_seconds=forward_seconds,extract_seconds=time.monotonic()-started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(0),peak_reserved_bytes=torch.cuda.max_memory_reserved(0),model_state_sha256=after["sha256"],
            same_forward=True,model_unchanged=True,RNG_state_restored=True,seed=h.SEED,preprocess=preprocess,mapping=mapping,
            input_map_sha256=h.array_sha(index),voxel_coords_sha256=h.array_sha(voxel),rulebook_sha256=h.array_sha(rule),AMP=False,raw_adapter_L2=False,text_L2=True,logit_scale=1.)
        return combined[:len(ids)].copy(),combined[len(ids):].copy(),record

    def finish(self):
        after=h.fingerprint(self.model); state=execution_state(self.torch)
        check_sequence_state(self.before,after,self.initial,state)
        require(h.array_sha(self.text)==self.text_sha,"resident text embeddings changed")
        return dict(before=self.before["sha256"],after=after["sha256"],parameters_and_buffers_unchanged=True,model_before=self.before,model_after=after,execution_before=self.initial,execution_after=state,text_embedding_sha256=self.text_sha)


class BudgetExceeded(RuntimeError): pass


class Budget:
    def __init__(self,seconds): self.started=time.monotonic(); self.seconds=seconds
    def check(self):
        if time.monotonic()-self.started>=self.seconds: raise BudgetExceeded("native cache wall budget exhausted")


class ManifestStore:
    def __init__(self,out,lock): self.path=Path(out)/"manifest.json"; self.lock=lock
    def read(self):
        with self.lock: return read_json(self.path) if self.path.exists() else {}
    def write(self,value):
        with self.lock: write_json(self.path,value)


def commit_scene(out,row,part,record,lock,budget):
    staging=out/".partial"/row["scene"]; staging.mkdir(parents=True,exist_ok=False)
    digest=save_npz(staging/"native_rows.npz",**part)
    record.update(status="committed",native_rows_sha256=digest,selected_points=len(part["row_index"]),bank_rows=row["bank_rows"])
    write_json(staging/"commit.json",record,exclusive=True)
    destination=out/"scenes"/row["scene"]; destination.parent.mkdir(parents=True,exist_ok=True)
    with lock:
        budget.check(); require(not destination.exists(),"scene already committed"); os.replace(staging,destination); budget.check()
    return dict(directory="scenes/"+row["scene"],native_rows_sha256=digest,commit_sha256=sha(destination/"commit.json"))


def execute(args,out,progress,budget,store):
    bank,runtime,data,smoke=[Path(v).resolve() for v in (args.bank_dir,args.runtime_dir,args.data_root,args.smoke_dir)]
    inputs={}
    def bind(path,expected=None):
        budget.check(); path=Path(path).resolve(); digest=sha(path)
        require(expected is None or digest==expected,"input SHA mismatch: "+str(path))
        require(str(path) not in inputs or inputs[str(path)]==digest,"input changed during cache: "+str(path)); inputs[str(path)]=digest; budget.check(); return digest
    progress("verify_A_gate_and_bank_identity_CPU",0)
    for name,digest in HELPER_SHA.items(): bind(Path(__file__).with_name(name),digest)
    code={name:bind(Path(__file__).with_name(name)) for name in ("cache_native.py","test_cache_native.py")}
    meta=h.validate_runtime(runtime,bind)
    require(os.environ.get("N7_ASSET_AUDIT_SHA256")==h.p.AUDIT_SHA,"dispatcher asset audit identity")
    bind(args.asset_audit,h.p.AUDIT_SHA); bind(args.weight,h.WEIGHT_SHA); bind(args.clip_weight,h.CLIP_SHA); bind(args.vocabulary,h.VOCAB_SHA)
    smoke_identity=smoke_gate(smoke,Path(args.smoke_audit).resolve(),meta,bind)
    bind(bank/"manifest.json",BANK_SHA); bind(bank/"control_memory.npz",CONTROL_SHA); bank_manifest=read_json(bank/"manifest.json")
    require(bank_manifest["status"]=="completed" and bank_manifest["control_memory_sha256"]==CONTROL_SHA and bank_manifest["control_nodes"]==POINTS,"fixed bank contract")
    memory=read_bank_identity(bank/"control_memory.npz"); rows=plan_rows(memory,bank_manifest,data)
    progress("freeze_support_geometry_before_reads_CPU",0)
    for i,row in enumerate(rows):
        row["geometry_sha256"]={k:bind(v) for k,v in row["paths"].items()}
        progress("freeze_support_geometry_before_reads_CPU",0,geometry_index=i+1,geometry_total=len(rows),scene=row["scene"])
    identity=dict(control_memory_sha256=CONTROL_SHA,bank_manifest_sha256=BANK_SHA,native_checkpoint_sha256=h.WEIGHT_SHA,clip_checkpoint_sha256=h.CLIP_SHA,vocabulary_sha256=h.VOCAB_SHA,
        runtime_manifest_sha256=inputs[str(runtime/"runtime_manifest.json")],asset_audit_sha256=h.p.AUDIT_SHA,helper_sha256=HELPER_SHA,code_sha256=code,
        seed=h.SEED,scenes=rows,labels_read=False,source_p0_read=False,geometry_provenance="new pre-read SHA freeze; support coord anchored byte-for-byte to fixed bank",**smoke_identity)
    identity_hash=json_sha(identity)
    record=dict(status="running",completed=False,calibration_allowed=False,cache_kind="native",identity=identity,identity_sha256=identity_hash,commits={},scenes_total=len(rows),scenes_completed=0,labels_read=False,method_success=False,formal_eligible=False,unlock_locked_validation=False)
    store.write(record); parts=[]; costs=[]; shuffle_scenes={}
    progress("load_one_native_encoder_and_text_GPU7",0)
    with h.private_import_paths(runtime):
        encoder=Encoder(args,out,inputs,smoke_identity); budget.check(); write_json(out/"runtime.json",encoder.runtime,exclusive=True)
        for index,row in enumerate(rows):
            started=time.monotonic(); budget.check(); progress("native_full_scene_GPU7",index,scene=row["scene"])
            for key,path in row["paths"].items(): bind(path,row["geometry_sha256"][key])
            raw={key:np.load(path,allow_pickle=False) for key,path in row["paths"].items()}
            indices,ids=selected_identity(memory,row,raw["coord"])
            require(raw["color"].shape==(row["raw_points"],3),"raw RGB size differs")
            shuffle_start=time.monotonic()
            permutation,shuffle=sattolo(row["scene"],row["raw_points"]); donor=permutation[ids].copy(); shuffle_seconds=time.monotonic()-shuffle_start; budget.check()
            scores,shuffled,detail=encoder.extract(raw,ids,donor); budget.check()
            require(detail["raw_points"]==row["raw_points"] and detail["forward_count"]==1,"one full scene forward required")
            part=payload(memory,row,raw["coord"],scores,shuffled,donor)
            for key,path in row["paths"].items(): bind(path,row["geometry_sha256"][key])
            scene_record=dict(scene=row["scene"],split="train",identity_sha256=identity_hash,geometry_sha256=row["geometry_sha256"],coord_bitwise_equal=True,
                labels_read=False,source_p0_read=False,shuffle=shuffle,shuffle_seconds=shuffle_seconds,whole_vectors_moved=True,score_equality_rejected=False,**detail)
            commit=commit_scene(out,row,part,scene_record,store.lock,budget)
            parts.append(part); shuffle_scenes[row["scene"]]=shuffle
            costs.append(dict(scene=row["scene"],raw_points=row["raw_points"],selected_points=len(indices),wall_seconds=time.monotonic()-started,shuffle_seconds=shuffle_seconds,forward_seconds=detail["forward_seconds"],peak_allocated_bytes=detail["peak_allocated_bytes"],peak_reserved_bytes=detail["peak_reserved_bytes"]))
            record["commits"][row["scene"]]=commit; record["scenes_completed"]=index+1; store.write(record)
            del raw,permutation,scores,shuffled
        progress("assemble_and_verify_native_cache_CPU",len(rows)); state=encoder.finish(); budget.check()
        write_json(out/"model_state.json",state,exclusive=True)
        cost=dict(cache_kind="native",source_cost_included=False,model_load_count=1,text_encode_count=1,scene_forward_count=len(rows),initialization_seconds=encoder.initialization_seconds,scene_costs=costs,total_scene_forward_seconds=sum(r["forward_seconds"] for r in costs),total_shuffle_seconds=sum(r["shuffle_seconds"] for r in costs),elapsed_before_final_seal_seconds=time.monotonic()-budget.started)
        del encoder
    final=assemble(memory,parts); save_npz(out/"native_support.npz",**final)
    require(len(record["commits"])==SCANS and len(final["point_id"])==POINTS,"incomplete cache cannot seal")
    for path,digest in list(inputs.items()): bind(path,digest)
    provenance=dict(input_identity=identity,identity_sha256=identity_hash,shuffle_scenes=shuffle_scenes,input_sha256=inputs,all_inputs_unchanged=True,scene_point_row_identity=True,coord_bitwise_equal=True,labels_read=False,source_p0_read=False)
    write_json(out/"input_identity.json",provenance,exclusive=True); write_json(out/"native_cost.json",cost,exclusive=True)
    files={name:sha(out/name) for name in sorted(expected_artifacts([r["scene"] for r in rows]))}
    actual={q.relative_to(out).as_posix() for q in out.rglob("*") if q.is_file()}
    require(actual==set(files)|{"run.json","progress.json","manifest.json"},"unexpected or missing cache artifacts")
    for scene,commit in record["commits"].items():
        require(files["scenes/"+scene+"/native_rows.npz"]==commit["native_rows_sha256"] and files["scenes/"+scene+"/commit.json"]==commit["commit_sha256"],"committed scene modified")
    budget.check()
    seal_identity=dict(identity,identity_sha256=identity_hash,shuffle_scenes=shuffle_scenes)
    seal=dict(schema_version=1,status="sealed",cache_kind="native",complete_native_support=True,files=files,input_identity=seal_identity,labels_read=False,calibration_executed=False,method_success=False,formal_eligible=False)
    seal_sha=write_json(out/"cache_seal.json",seal,exclusive=True); budget.check()
    record.update(status="completed",completed=True,calibration_allowed=True,cache_seal_sha256=seal_sha,native_support_sha256=files["native_support.npz"],artifact_sha256=files,
        input_sha256=inputs,shuffle_scenes=shuffle_scenes,support_rows_all_written_once=True,model_state_sha256_before=state["before"],model_state_sha256_after=state["after"],model_unchanged=True,
        scene_costs=costs,model_load_count=1,text_encode_count=1,forward_count=len(rows),total_forward_seconds=cost["total_scene_forward_seconds"],initialization_seconds=cost["initialization_seconds"])
    return record


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("bank-dir","runtime-dir","weight","clip-weight","vocabulary","asset-audit","smoke-dir","smoke-audit","out-dir"): parser.add_argument("--"+name,required=True)
    parser.add_argument("--data-root",default=DATA_ROOT); parser.add_argument("--wall-seconds",type=float,required=True)
    args=parser.parse_args(argv); require(np.isfinite(args.wall_seconds) and 0<args.wall_seconds<=1800,"explicit wall budget must be in (0,1800]")
    out=Path(args.out_dir).resolve()
    for raw in (args.bank_dir,args.runtime_dir,args.data_root,args.smoke_dir,str(Path(args.smoke_audit).parent),str(Path(args.weight).parent),str(Path(args.clip_weight).parent),str(Path(args.vocabulary).parent),str(Path(args.asset_audit).parent)):
        path=Path(raw).resolve(); require(out!=path and out not in path.parents and path not in out.parents,"output must be isolated")
    out.mkdir(parents=True,exist_ok=True); require(not any(out.iterdir()),"OUT nonempty; preserve attempt, no resume")
    lock=threading.RLock(); store=ManifestStore(out,lock); budget=Budget(args.wall_seconds); done=threading.Event(); success_verified=threading.Event()
    state=dict(status="running",phase="start_CPU",index=0,total=SCANS,pid=os.getpid(),physical_gpu=7,cpu_threads=4,wall_seconds=args.wall_seconds,completed=False,calibration_allowed=False,labels_read=False,method_success=False,formal_eligible=False,unlock_locked_validation=False)
    def progress(phase,index,**extra):
        with lock:
            state.update(phase=phase,index=index,elapsed_seconds=time.monotonic()-budget.started,**extra)
            write_json(out/"run.json",state); write_json(out/"progress.json",state)
            print("[N7-native-cache]",phase,index,"/",SCANS,extra.get("scene",""),state["status"],flush=True)
    def fail(status,error,force=False):
        with lock:
            if state["status"]!="running" and not (force and state["status"]=="completed" and not success_verified.is_set()): return
            state.update(status=status,error=error,completed=False,calibration_allowed=False)
            record=store.read(); record.update(state); store.write(record)
            progress(state["phase"],state["index"])
    def watchdog():
        while not done.wait(.1):
            try: budget.check()
            except BudgetExceeded as error:
                with lock:
                    if success_verified.is_set() or state["status"] not in ("running","completed"): return
                    try: fail("budget_exhausted",str(error),force=True)
                    finally: os._exit(2)
    progress("start_CPU",0); monitor=threading.Thread(target=watchdog,daemon=True); monitor.start()
    try:
        result=execute(args,out,progress,budget,store)
        with lock:
            budget.check(); result.update(wall_seconds=args.wall_seconds,elapsed_seconds=time.monotonic()-budget.started)
            store.write(result); progress("finished_native_cache",SCANS,status="completed",completed=True,calibration_allowed=True)
            budget.check(); success_verified.set()
        return 0
    except BudgetExceeded as error:
        fail("budget_exhausted",str(error),force=True); return 2
    except Exception as error:
        detail=traceback.format_exc()
        with lock: state["traceback"]=detail
        print(detail,file=sys.stderr,flush=True); fail("failed",type(error).__name__+": "+str(error),force=True); return 1
    finally:
        done.set(); monitor.join(timeout=1)


if __name__=="__main__": sys.exit(main())
