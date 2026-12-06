#!/usr/bin/env python3
"""N4 fixed base-only episodic relation probe; no encoder, new GT, or source updates.
CLI --bank-dir BANK --out-dir OUT --wall-seconds 900. GPU execution only via main.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "4"
sys.dont_write_bytecode = True
import numpy as np

BANK_SHA = "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
MANIFEST_SHA = "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
IDENTITY_SHA = "628d8e43e66779aa0b7801a2ee751b5230efcba7c8351f7df754d0792c0b37d9"
RAW_IDS = (23,8,18,16,10,3,14,6,4,1,2,0,48,35,118,172,7,12,13,41,5,22,11,80,61,45,24,15,19,17,26,28,27,21,9,29,40,31,42,81,25,36,85,34,32,39,53,103,47,20,51,54,173,117,101,71,65)
A = ("scene0055", "scene0066", "scene0115", "scene0118", "scene0126", "scene0201")
B = ("scene0078", "scene0173", "scene0467", "scene0487", "scene0489", "scene0602")
SEEDS = (20261107, 20261108)
BRANCHES = ("raw_cosine", "linear_relation", "embedding_cosine", "nonlinear_relation")
STEPS, WAY, SUPPORT, QUERY, DIM, HIDDEN = 600, 4, 16, 16, 256, 64
PARAMS = dict(seeds=list(SEEDS), steps=STEPS, way=WAY, support=SUPPORT, query=QUERY, input_dim=DIM, hidden=HIDDEN,
              optimizer="AdamW", lr=.001, weight_decay=.0001, logit_scale=10., grad_clip=5., dtype="float32", AMP=False,
              scheduler=False, dropout=False, early_stopping=False, room_sides=dict(A=list(A), B=list(B)),
              episode_rng="numpy.default_rng(seed), class choice then independent equal-probability A/B direction",
              control_tie_order=list(BRANCHES[:3]), room_score_weight="equal weight per remaining physical room within class",
              raw_normalization="row L2, zero stays zero; float32 norm floor 1e-12", support_summary="mean raw-L2 support then L2; no source prototype edits")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, exclusive=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as f: f.write(text)
    else:
        temporary = path.with_suffix(".tmp"); temporary.write_text(text, encoding="utf-8"); os.replace(temporary, path)
    return sha(path)


def load_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as f:
        require(len(f.files) == len(set(f.files)), "duplicate NPZ fields")
        return {k:f[k] for k in (f.files if keys is None else keys)}


def save_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f: np.savez(f, **arrays)
    return sha(path)


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), np.float32(1e-12))


def physical_rooms(scans):
    require(all(re.fullmatch(r"scene\d{4}_\d{2}", str(s)) for s in scans), "invalid scan identity")
    return np.asarray([str(s)[:9] for s in scans])


def validate_bank(bank):
    memory_path, manifest_path = bank/"control_memory.npz", bank/"manifest.json"
    require(sha(memory_path) == BANK_SHA and sha(manifest_path) == MANIFEST_SHA, "fixed bank/manifest SHA mismatch")
    m = read_json(manifest_path)
    require(m["status"] == "completed" and m["dataset"] == "ScanNet200" and m["num_classes"] == 57 and m["num_base"] == 12 and m["shot"] == 5 and m["regis"] == 1, "bank identity mismatch")
    require(m["identity_sha256"] == IDENTITY_SHA == json_sha(m["identity"]), "bank root identity mismatch")
    require(m["control_memory_sha256"] == BANK_SHA and m["control_nodes"] == 7135, "control bank binding mismatch")
    require(m["query_gt_used"] is False and all(m[k] is True for k in ("model_unchanged", "selected_point_labels_rechecked", "shared_forward")), "support permissions not established")
    require(m["model_sha256_before"] == m["model_sha256_after"], "source changed before bank freeze")
    require(tuple(c["raw_class_id"] for c in m["classes"]) == RAW_IDS and all(c == dict(class_id=i, raw_class_id=RAW_IDS[i], name=m["class_names"][i], is_base=i<12) for i,c in enumerate(m["classes"])), "base-first class mapping")
    data = load_npz(memory_path, ("feat", "label", "scene", "point_id", "coord"))
    x,y,scans,ids,coord = (data[k] for k in ("feat", "label", "scene", "point_id", "coord"))
    require(x.shape == (7135,256) and x.dtype.kind == "f" and np.isfinite(x).all(), "support feature schema")
    require(y.shape == scans.shape == ids.shape == (7135,) and y.dtype.kind in "iu" and ids.dtype.kind in "iu", "support identity schema")
    require(coord.shape == (7135,3) and np.isfinite(coord).all() and np.all(ids>=0), "support original coord/ID schema")
    require(len(set(zip(scans.tolist(),ids.tolist()))) == 7135 and np.array_equal(np.unique(y),np.arange(57)), "support raw uniqueness/class coverage")
    rooms = physical_rooms(scans)
    require(all(m["physical_scene_by_scene"][str(s)] == str(r) for s,r in zip(scans,rooms)), "physical-room mapping")
    budgets = {str(s):{str(int(c)):int(((scans==s)&(y==c)).sum()) for c in np.unique(y[scans==s])} for s in np.unique(scans)}
    require(budgets == m["scene_class_unique_budgets"] == m["identity"]["scene_class_unique_budgets"], "scene/class budgets changed")
    require(np.bincount(y,minlength=57).tolist() == [m["class_unique_budgets"][str(c)] for c in range(57)], "class budgets changed")
    registered = {(e["scene"], e["class_id"]) for e in m["registration"]["entries"]}
    require(all(int(c) in m["allowed_labels_by_scene"][str(s)] and str(int(c)) in m["authorized_labels"][str(s)]["authorized_class_point_counts"]
                and int(pid) < m["authorized_labels"][str(s)]["raw_points"] and (c<12 or (str(s),int(c)) in registered)
                for s,pid,c in zip(scans,ids,y)), "unauthorized support label/point")
    return data, rooms


def split_indices(labels, rooms, scans=None, strict=True):
    base = np.flatnonzero(labels < 12); training_rooms = set(rooms[base])
    excluded = np.flatnonzero((labels>=12)&np.isin(rooms,list(training_rooms)))
    query = np.flatnonzero((labels>=12)&~np.isin(rooms,list(training_rooms)))
    pool = np.sort(np.r_[base,query])
    require(np.array_equal(np.unique(labels[base]),np.arange(12)), "all 12 base training classes required")
    for c in range(12):
        r = set(rooms[base[labels[base]==c]])
        require(len(r)==2 and len(r&set(A))==len(r&set(B))==1, "each base class needs one room per global side")
    if strict:
        require((len(base),len(excluded),len(query),len(pool))==(1529,62,5544,7073), "fixed N4 counts mismatch")
        require(training_rooms==set(A)|set(B), "fixed 12 base rooms mismatch")
        require({r:int((rooms[excluded]==r).sum()) for r in np.unique(rooms[excluded])}=={"scene0126":30,"scene0487":32}, "fixed overlap exclusion mismatch")
        require(scans is not None and len(np.unique(scans[query]))==223 and np.array_equal(np.unique(labels[query]),np.arange(12,57)), "fixed novel query identity")
    for room in np.unique(rooms[query]):
        allowed = pool[rooms[pool]!=room]
        require(np.array_equal(np.unique(labels[allowed]),np.arange(57)), "not_valid: class missing after whole-query-room exclusion")
    return dict(base_index=base,excluded_index=excluded,query_index=query,candidate_pool_index=pool)


def episodes(base_indices, base_labels, base_rooms, value, steps=STEPS, way=WAY, support=SUPPORT, query=QUERY):
    require(np.all((base_labels>=0)&(base_labels<12)), "novel label reached episode builder")
    rng = np.random.default_rng(value)
    sup = np.empty((steps,way,support),dtype=np.int64); qry=np.empty((steps,way,query),dtype=np.int64)
    classes=np.empty((steps,way),dtype=np.int64); direction=np.empty(steps,dtype=np.int8)
    for step in range(steps):
        chosen=rng.choice(12,way,replace=False); direction[step]=rng.integers(2); classes[step]=chosen
        srooms,qrooms=(A,B) if direction[step]==0 else (B,A)
        for j,c in enumerate(chosen):
            si=np.flatnonzero((base_labels==c)&np.isin(base_rooms,srooms)); qi=np.flatnonzero((base_labels==c)&np.isin(base_rooms,qrooms))
            require(len(si)>=support and len(qi)>=query, "insufficient base episode points; no replacement")
            sup[step,j]=rng.choice(si,support,replace=False); qry[step,j]=rng.choice(qi,query,replace=False)
        require(not set(base_rooms[sup[step].ravel()])&set(base_rooms[qry[step].ravel()]), "episode rooms cross sides")
    return dict(support_local_index=sup,query_local_index=qry,support_bank_index=base_indices[sup],query_bank_index=base_indices[qry],
                classes=classes,direction=direction,local_query_target=np.repeat(np.arange(way),query))


def build_model(torch, branch, dim=DIM, hidden=HIDDEN):
    nn = torch.nn
    if branch=="raw_cosine": return None
    if branch=="linear_relation": return nn.Linear(2*dim,1)
    if branch=="embedding_cosine": return nn.Sequential(nn.Linear(dim,hidden),nn.ReLU(),nn.Linear(hidden,dim))
    if branch=="nonlinear_relation": return nn.Sequential(nn.Linear(2*dim,hidden),nn.ReLU(),nn.Linear(hidden,1))
    raise ValueError("unknown fixed branch")


def relation_scores(torch, branch, model, queries, summaries):
    if branch=="raw_cosine": return queries@summaries.T
    if branch=="embedding_cosine":
        return torch.nn.functional.normalize(model(queries),dim=-1)@torch.nn.functional.normalize(model(summaries),dim=-1).T
    q,s=queries[:,None,:],summaries[None,:,:]
    pair=torch.cat((torch.abs(q-s),q*s),dim=-1)
    return model(pair).squeeze(-1)


def state_sha(model):
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        arr=value.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name,str(arr.dtype),list(arr.shape)]).encode()); h.update(arr.tobytes())
    return h.hexdigest()


def set_seed(torch,value,device):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)
    if str(device).startswith("cuda"): torch.cuda.manual_seed_all(value)


def train_model(torch,branch,base_features,episode,seed,device,progress=lambda *a:None,steps=STEPS,dim=DIM,hidden=HIDDEN):
    require(base_features.ndim==2 and base_features.shape[1]==dim, "base feature dimensions")
    set_seed(torch,seed,device)
    model=build_model(torch,branch,dim,hidden).to(device); model.train()
    initial=state_sha(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    x=torch.as_tensor(base_features,dtype=torch.float32,device=device)
    si=torch.as_tensor(episode["support_local_index"],device=device); qi=torch.as_tensor(episode["query_local_index"],device=device)
    targets=torch.as_tensor(episode["local_query_target"],dtype=torch.long,device=device)
    losses,grad_norms=[],[]
    for step in range(steps):
        summary=torch.nn.functional.normalize(x[si[step]].mean(1),dim=-1)
        queries=x[qi[step]].reshape(-1,dim)
        optimizer.zero_grad(set_to_none=True)
        logits=10.*relation_scores(torch,branch,model,queries,summary)
        loss=torch.nn.functional.cross_entropy(logits,targets)
        require(bool(torch.isfinite(loss)), "nonfinite base training loss")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        require(bool(torch.isfinite(norm)), "nonfinite gradient norm")
        optimizer.step()
        losses.append(float(loss.detach())); grad_norms.append(float(norm))
        progress(step+1)
    model.eval(); model.requires_grad_(False)
    return model,dict(loss=losses,preclip_gradient_norm=grad_norms,parameter_count=sum(p.numel() for p in model.parameters()),
        initial_state_sha256=initial,final_state_sha256=state_sha(model),seed=seed,steps=steps,base_only_training=True,
        no_early_stopping=True,optimizer=dict(name="AdamW",lr=.001,weight_decay=.0001),logit_scale=10.,clip_norm=5.,eval=True,frozen=True)


def candidate_view(x,labels,rooms,pool,query_room):
    allowed=pool[rooms[pool]!=query_room]  # Exclude physical room BEFORE reading candidate labels.
    candidate_labels=labels[allowed]
    require(np.array_equal(np.unique(candidate_labels),np.arange(57)), "not_valid: incomplete 57-class candidate set")
    require(not np.any(rooms[allowed]==query_room), "query room remains among candidates")
    return x[allowed],candidate_labels,rooms[allowed],allowed


def room_summaries(candidate_features,candidate_labels,candidate_rooms,num_classes=57):
    summaries,classes,rooms=[],[],[]
    require(np.array_equal(np.unique(candidate_labels),np.arange(num_classes)), "not_valid: missing candidate class")
    for c in range(num_classes):
        for room in np.unique(candidate_rooms[candidate_labels==c]):
            idx=(candidate_labels==c)&(candidate_rooms==room)
            summaries.append(normalize(candidate_features[idx].mean(0))); classes.append(c); rooms.append(room)
    return np.asarray(summaries,dtype=np.float32),np.asarray(classes,dtype=np.int64),np.asarray(rooms)


def predict_room(torch,branch,model,query_features,candidate_features,candidate_labels,candidate_rooms,device,num_classes=57):
    """No query labels or query-derived statistics are accepted by this interface."""
    summary,classes,_=room_summaries(candidate_features,candidate_labels,candidate_rooms,num_classes)
    counts=np.bincount(classes,minlength=num_classes)
    weights=np.zeros((len(classes),num_classes),dtype=np.float32)
    weights[np.arange(len(classes)),classes]=1./counts[classes]
    s=torch.as_tensor(summary,device=device); w=torch.as_tensor(weights,device=device)
    result=np.empty((len(query_features),num_classes),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(query_features),128):
            q=torch.as_tensor(query_features[start:start+128],dtype=torch.float32,device=device)
            result[start:start+128]=(relation_scores(torch,branch,model,q,s)@w).float().cpu().numpy()
    require(np.isfinite(result).all(), "nonfinite inference score")
    return result


def accuracy(scores,y,num_classes=57,num_base=12):
    require(scores.shape==(len(y),num_classes) and np.isfinite(scores).all(), "score dimensions")
    require(y.dtype.kind in "iu" and np.all((y>=num_base)&(y<num_classes)), "query labels must be eligible novel only")
    pred=scores.argmax(1)
    cm=np.bincount(y*num_classes+pred,minlength=num_classes*num_classes).reshape(num_classes,num_classes)
    counts=cm.sum(1)[num_base:]; require(np.all(counts>0), "all novel classes must be represented")
    ca=100.*np.diag(cm)[num_base:]/counts
    return dict(macro_accuracy=float(ca.mean()),micro_accuracy=float(100.*(pred==y).mean()),class_accuracy=ca.tolist(),
                class_counts=counts.tolist(),novel_to_base_percent=float(100.*(pred<num_base).mean()),cm=cm.tolist())


def decision(rows):
    best=min(range(3),key=lambda i:(-rows[i]["macro_accuracy"],i))
    main,control=rows[3],rows[best]
    gain=main["macro_accuracy"]-control["macro_accuracy"]
    improved=int(np.sum(np.asarray(main["class_accuracy"])>np.asarray(control["class_accuracy"])))
    gates=dict(macro_at_least_one_pp=gain>=1.,micro_not_lower=main["micro_accuracy"]>=control["micro_accuracy"],at_least_23_classes=improved>=23)
    return dict(best_control=BRANCHES[best],best_control_index=best,macro_gain_pp=gain,
        micro_gain_pp=main["micro_accuracy"]-control["micro_accuracy"],strictly_improved_classes=improved,gates=gates,passed=all(gates.values()))


def evaluate_saved(out,bank,artifacts,progress):
    seal_path=out/"prediction_seal.json"
    require(seal_path.is_file(), "all eight outputs must be sealed before query labels")
    seal=read_json(seal_path)
    require(seal["artifacts"]==artifacts and seal["predictions_before_query_evaluation"] is True and seal["seeds"]==list(SEEDS) and seal["branches"]==list(BRANCHES), "global prediction seal mismatch")
    required={"split_identity.npz","candidate_room_indices.npz"}
    for seed in SEEDS:
        required|={f"seed_{seed}/episodes.npz",f"seed_{seed}/predictions.npz"}
        for branch in BRANCHES[1:]: required|={f"seed_{seed}/{branch}.pt",f"seed_{seed}/{branch}_training.json"}
    require(set(artifacts)==required,"incomplete sealed output/model/episode set")
    for relative,digest in artifacts.items(): require(sha(out/relative)==digest,"sealed artifact changed: "+relative)
    split=load_npz(out/"split_identity.npz")
    require(sha(bank/"control_memory.npz")==BANK_SHA and sha(bank/"manifest.json")==MANIFEST_SHA,"evaluation input changed")
    progress("evaluate_sealed_novel_query_labels_CPU",0,2)
    labels=load_npz(bank/"control_memory.npz",("label",))["label"]  # Sole post-seal query-evaluation label reader.
    qidx=split["query_index"]; y=labels[qidx]
    result=[]; cms=[]
    for j,seed in enumerate(SEEDS):
        progress("evaluate_sealed_novel_query_labels_CPU",j,2,seed=seed)
        saved=load_npz(out/f"seed_{seed}/predictions.npz")
        require(np.array_equal(saved["query_index"],qidx) and saved["scores"].shape==(4,len(qidx),57), "sealed query identity")
        require(np.array_equal(saved["predictions"],saved["scores"].argmax(2)),"saved argmax mismatch")
        rows=[]
        for k,branch in enumerate(BRANCHES):
            met=accuracy(saved["scores"][k],y); pred=saved["predictions"][k]
            per_room={}
            for room in np.unique(saved["query_room"]):
                keep=saved["query_room"]==room; n=int(keep.sum())
                per_room[str(room)]=dict(points=n,correct=int((pred[keep]==y[keep]).sum()),accuracy=float(100.*(pred[keep]==y[keep]).mean()),
                    novel_to_base=int((pred[keep]<12).sum()))
            rows.append(dict(branch=branch,**met,per_room=per_room))
            cms.append(np.asarray(met["cm"],dtype=np.int64))
        gate=decision(rows); reference=gate["best_control_index"]
        main=saved["predictions"][3]; ref=saved["predictions"][reference]
        masks=((ref!=y)&(main==y),(ref==y)&(main!=y),(ref!=y)&(main!=y)&(main!=ref))
        gate["class_changes"]={name:np.bincount(y[mask]-12,minlength=45).tolist() for name,mask in zip(("corrected","damaged","changed_wrong_to_wrong"),masks)}
        gate["room_changes"]={str(room):{name:int((mask&(saved["query_room"]==room)).sum()) for name,mask in zip(("corrected","damaged","changed_wrong_to_wrong"),masks)} for room in np.unique(saved["query_room"])}
        result.append(dict(seed=seed,rows=rows,comparison=gate))
    return dict(seeds=result,decision="continue_conditional" if all(r["comparison"]["passed"] for r in result) else "stop"),np.asarray(cms).reshape(2,4,57,57)


def execute(bank,out,progress,check):
    check(); data,rooms=validate_bank(bank)
    labels=data.pop("label")  # Only permission/split/candidate-support owner retains full authorized bank labels.
    split=split_indices(labels,rooms,data["scene"])
    x=normalize(data["feat"]); base=split["base_index"]; query=split["query_index"]; pool=split["candidate_pool_index"]
    artifacts={}; source={name:sha(Path(__file__).with_name(name)) for name in ("run_probe.py","test_probe.py")}
    input_sha=dict(control_memory=BANK_SHA,manifest=MANIFEST_SHA)
    artifacts["split_identity.npz"]=save_npz(out/"split_identity.npz",**split,scene=data["scene"],room=rooms,point_id=data["point_id"],coord=data["coord"])
    query_rooms=np.unique(rooms[query]); candidate_index={}
    for i,room in enumerate(query_rooms):
        allowed=pool[rooms[pool]!=room]
        require(not np.intersect1d(allowed,query[rooms[query]==room]).size,"query/candidate self overlap")
        candidate_index[f"room_{i:03d}_candidate_index"]=allowed
    artifacts["candidate_room_indices.npz"]=save_npz(out/"candidate_room_indices.npz",query_rooms=query_rooms,**candidate_index)
    episode_by_seed={}
    for value in SEEDS:
        episode=episodes(base,labels[base],rooms[base],value)
        name=f"seed_{value}/episodes.npz"; artifacts[name]=save_npz(out/name,**episode); episode_by_seed[value]=episode
    write_json(out/"data_boundary.json",dict(input_sha256=input_sha,source_sha256=source,parameters=PARAMS,
        base_train_points=len(base),excluded_novel_points=len(split["excluded_index"]),query_points=len(query),candidate_pool_points=len(pool),
        query_label_access="authorized split/permission metadata only before seal; prediction receives candidate labels after excluding all query-room rows",
        training_inputs="base-only normalized feature matrix plus pre-generated base-only episode indices and 4-way local targets",
        prediction_inputs="query features only; candidate features/labels/rooms from other physical rooms; no query label argument",
        evaluation_inputs="label column reread only after complete two-seed global artifact seal",encoder_unseen=False,
        source_model_loaded=False,source_parameters_modified=False,formal_eligible=False,unlock_locked_validation=False),exclusive=True)
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="7","only GPU7 is authorized")
    import torch
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,"exactly one visible CUDA device required")
    torch.cuda.set_device(0); device=torch.device("cuda:0")
    torch.backends.cudnn.benchmark=False; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats(0)
    runtime=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,device="cuda:0",physical_gpu=7,
                 cpu_threads=4,gpu_name=torch.cuda.get_device_name(0),AMP=False)
    write_json(out/"runtime.json",runtime,exclusive=True)
    total_steps=0; trained=[]
    for value in SEEDS:
        models={"raw_cosine":None}; episode=episode_by_seed[value]
        episode_sha=artifacts[f"seed_{value}/episodes.npz"]
        for branch in BRANCHES[1:]:
            def step_progress(step):
                check()
                if step==1 or step%20==0 or step==STEPS:
                    progress("train_base_episodes_GPU7",total_steps+step,3600,seed=value,branch=branch,step=step,steps=STEPS,total_steps=3600)
            model,record=train_model(torch,branch,x[base],episode,value,device,step_progress)
            require(record["parameter_count"]=={"linear_relation":513,"embedding_cosine":33088,"nonlinear_relation":32897}[branch],"fixed model capacity mismatch")
            record.update(episode_sha256=episode_sha,training_bank_index=base.tolist(),training_physical_rooms=sorted(set(rooms[base])),
                          train_classes=list(range(12)),novel_used_for_training=False,query_used_for_early_stop=False,source_sha256=source)
            file=f"seed_{value}/{branch}.pt"
            with (out/file).open("xb") as stream: torch.save(model.state_dict(),stream)
            artifacts[file]=sha(out/file)
            file=f"seed_{value}/{branch}_training.json"; artifacts[file]=write_json(out/file,record,exclusive=True)
            total_steps+=STEPS; models[branch]=model; trained.append(dict(seed=value,branch=branch,episode_sha256=episode_sha,parameter_count=record["parameter_count"]))
        score=np.empty((4,len(query),57),dtype=np.float32)
        frozen_hash={branch:state_sha(models[branch]) for branch in BRANCHES[1:]}
        for ri,room in enumerate(query_rooms):
            check(); local=np.flatnonzero(rooms[query]==room)
            cfeat,cy,cr,allowed=candidate_view(x,labels,rooms,pool,room)
            require(np.array_equal(allowed,candidate_index[f"room_{ri:03d}_candidate_index"]),"candidate identity changed")
            for j,branch in enumerate(BRANCHES):
                progress("predict_room_excluded_support_GPU7",ri,len(query_rooms),seed=value,branch=branch,queryroom=str(room),queryroom_index=ri,queryroom_total=len(query_rooms),trained_steps=total_steps)
                score[j,local]=predict_room(torch,branch,models[branch],x[query[local]],cfeat,cy,cr,device)
        require(all(state_sha(models[b])==frozen_hash[b] for b in BRANCHES[1:]),"trained model changed in inference")
        file=f"seed_{value}/predictions.npz"
        artifacts[file]=save_npz(out/file,scores=score,predictions=score.argmax(2).astype(np.int16),query_index=query,candidate_pool_index=pool,
                                query_scene=data["scene"][query],query_room=rooms[query],query_point_id=data["point_id"][query],
                                candidate_scene=data["scene"][pool],candidate_room=rooms[pool],candidate_point_id=data["point_id"][pool])
        del models,score
    check(); require(total_steps==3600,"incomplete fixed training")
    require(sha(bank/"control_memory.npz")==BANK_SHA and sha(bank/"manifest.json")==MANIFEST_SHA,"inputs changed before seal")
    require(all(sha(Path(__file__).with_name(n))==d for n,d in source.items()),"source changed during probe")
    seal=dict(predictions_before_query_evaluation=True,artifacts=dict(artifacts),input_sha256=input_sha,source_sha256=source,
              seeds=list(SEEDS),branches=list(BRANCHES),parameters=PARAMS,trained_models=trained,total_steps=total_steps,
              data_boundary_sha256=sha(out/"data_boundary.json"),runtime_sha256=sha(out/"runtime.json"))
    seal_sha=write_json(out/"prediction_seal.json",seal,exclusive=True)
    del labels  # Evaluator reacquires eligible query labels only after the persisted global seal.
    result,cm=evaluate_saved(out,bank,artifacts,progress); check()
    artifacts["evaluation.npz"]=save_npz(out/"evaluation.npz",cm=cm,seeds=np.asarray(SEEDS),branches=np.asarray(BRANCHES))
    result.update(status="completed",completed=True,method_success=False,formal_eligible=False,unlock_locked_validation=False,
        query_split="support-bank novel class transfer diagnostic, not dev/locked/val",encoder_unseen=False,
        source_model_loaded=False,parameters=PARAMS,runtime=runtime,artifact_sha256=artifacts,prediction_seal_sha256=seal_sha,
        input_sha256=input_sha,source_sha256=source,total_steps=total_steps,trained_models=trained,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(0),peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
        limitations=["1529 unique base points in 12 physical rooms; pair combinations are not independent samples.",
                     "Frozen source encoder has seen registered support; novel labels do not enter relation training.",
                     "Positive diagnostic is conditional only; no formal HM/base retention or locked validation claim."])
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-dir",required=True); parser.add_argument("--out-dir",required=True)
    parser.add_argument("--wall-seconds",type=float,default=900.)
    args=parser.parse_args(argv); require(np.isfinite(args.wall_seconds) and 0<args.wall_seconds<=900,"wall seconds must be in (0,900]")
    bank,out=Path(args.bank_dir).resolve(),Path(args.out_dir).resolve()
    require(out!=bank and bank not in out.parents and out not in bank.parents,"output must be isolated from input bank")
    out.mkdir(parents=True,exist_ok=True); require(not any(out.iterdir()),"OUT nonempty; refuse overwrite")
    started=time.monotonic(); lock=threading.RLock(); done=threading.Event()
    state=dict(status="running",phase="start_CPU",index=0,total=3600,device="cuda:0",physical_gpu=7,cpu_threads=4,
               pid=os.getpid(),wall_seconds=args.wall_seconds,completed=False,method_success=False,formal_eligible=False,unlock_locked_validation=False)
    def check():
        if time.monotonic()-started>=args.wall_seconds: raise TimeoutError("N4 900-second total budget exhausted")
    def progress(phase,index,total,**extra):
        with lock:
            state.update(phase=phase,index=index,total=total,elapsed_seconds=time.monotonic()-started,**extra)
            write_json(out/"run.json",state); write_json(out/"progress.json",state)
            print("[N4]",phase,index,"/",total,extra.get("seed",""),extra.get("branch",""),state["status"],flush=True)
    def fail(status,error):
        with lock:
            if state["status"]!="running": return
            progress(state["phase"],state["index"],state["total"],status=status,error=error,completed=False,decision="incomplete")
            if not (out/"summary.json").exists(): write_json(out/"summary.json",dict(state),exclusive=True)
    def watchdog():
        while not done.wait(.1):
            try: check()
            except TimeoutError as error:
                with lock:
                    if state["status"]!="running": return
                    try: fail("budget_exhausted",str(error))
                    finally: os._exit(2)
    progress("start_CPU",0,3600); monitor=threading.Thread(target=watchdog,daemon=True); monitor.start()
    try:
        result=execute(bank,out,progress,check)
        with lock:
            check(); result.update(elapsed_seconds=time.monotonic()-started,wall_seconds=args.wall_seconds)
            write_json(out/"summary.json",result,exclusive=True)
            progress("finished_N4",3600,3600,status="completed",completed=True,decision=result["decision"])
        return 0
    except TimeoutError as error:
        fail("budget_exhausted",str(error)); return 2
    except Exception as error:
        fail("failed",type(error).__name__+": "+str(error)); return 1
    finally:
        done.set(); monitor.join(timeout=1)


if __name__=="__main__":
    sys.exit(main())
