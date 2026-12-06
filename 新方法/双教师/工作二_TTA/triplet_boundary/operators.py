"""N21 fixed triplets plus the caller-provided frozen N16 residual/readout core."""
import hashlib
import numpy as np
import torch
import torch.nn.functional as F

D, WIDTH, CLASSES, STEPS = 256, 16, 57, 200
BRANCHES = ("ce_only", "triplet_allroom", "triplet_rowshuffle", "triplet_crossroom")


def require(ok, message):
    if not bool(ok): raise ValueError(message)


def unit_rows(value):
    norms = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    require(torch.isfinite(value).all() and torch.isfinite(norms).all() and (norms > 0).all(), "nonfinite or zero-norm feature")
    return value/norms


def _nearest_three(unit, labels, rooms, anchors, shuffled, block_size=128):
    """All inputs sorted by original bank row; argmin therefore breaks exact ties."""
    result = {b: ([], []) for b in BRANCHES[1:]}; norms = np.square(unit).sum(1)
    candidates = np.arange(len(unit))
    for start in range(0, len(anchors), block_size):
        ai = anchors[start:start+block_size]
        distance = norms[ai, None]+norms[None, :]-2*(unit[ai]@unit.T)
        require(np.isfinite(distance).all() and distance.min() >= -1e-10, "distance negative beyond roundoff tolerance")
        np.maximum(distance, 0., out=distance)
        different_room = rooms[ai, None] != rooms[None, :]
        not_self = ai[:, None] != candidates[None, :]
        for branch in BRANCHES[1:]:
            used = shuffled if branch == "triplet_rowshuffle" else labels
            same = used[ai, None] == used[None, :]
            allowed = not_self if branch == "triplet_allroom" else not_self&different_room
            positive, negative = allowed&same, allowed&~same
            require(positive.any(1).all() and negative.any(1).all(), "fixed anchor lacks positive/negative candidate")
            result[branch][0].append(np.where(positive, distance, np.inf).argmin(1))
            result[branch][1].append(np.where(negative, distance, np.inf).argmin(1))
    return {b: (np.concatenate(v[0]), np.concatenate(v[1])) for b,v in result.items()}


def prepare_triplets(feat_train, label_train, room_train, row_train):
    x=np.asarray(feat_train,np.float64); y=np.asarray(label_train); rooms=np.asarray(room_train); rows=np.asarray(row_train)
    require(x.ndim == 2 and x.shape[1] == D and len(x), "feature shape mismatch")
    require(y.shape == rooms.shape == rows.shape == (len(x),), "training axes mismatch")
    require(y.dtype.kind in "iu" and np.array_equal(np.unique(y),np.arange(CLASSES)), "all 57 CE classes required")
    require(rooms.dtype.kind in "US" and rows.dtype.kind in "iu" and (rows >= 0).all() and len(np.unique(rows)) == len(rows), "invalid room/unique original row")
    norms=np.linalg.norm(x,axis=1)
    require(np.isfinite(x).all() and np.isfinite(norms).all() and (norms > 0).all(), "nonfinite or zero-norm frozen feature")
    room_count=np.asarray([len(np.unique(rooms[y == c])) for c in range(CLASSES)],np.int64)
    eligible=np.flatnonzero(room_count >= 2); require(len(eligible), "no eligible metric class")
    order=np.argsort(rows,kind="stable"); sy=y[order]; sr=rooms[order]
    anchor_sorted=np.flatnonzero(np.isin(sy,eligible)); anchors=order[anchor_sorted]
    pseudo=np.random.Generator(np.random.PCG64(20261107)).permutation(sy)
    pairs=_nearest_three((x/norms[:,None])[order],sy,sr,anchor_sorted,pseudo)
    weights=np.zeros(len(y),np.float64)
    for c in eligible:
        ci=np.flatnonzero(y == c); _,inverse,count=np.unique(rooms[ci],return_inverse=True,return_counts=True)
        weights[ci]=1./(len(eligible)*len(count)*count[inverse])
    metric=weights[anchors]; require(abs(metric.sum()-1) < 1e-12,"metric anchor mass must sum to one")
    shuffled=np.empty_like(y); shuffled[order]=pseudo
    result=dict(anchor_index=anchors.astype(np.int64),anchor_row=rows[anchors].astype(np.int64),metric_weight=metric,
                eligible_classes=eligible.astype(np.int64),excluded_classes=np.flatnonzero(room_count < 2).astype(np.int64),
                class_room_count=room_count,anchor_count_by_class=np.bincount(y[anchors],minlength=CLASSES),
                label=y.astype(np.int64),room=rooms.astype(str),row=rows.astype(np.int64),shuffled_label=shuffled.astype(np.int64),
                feature_sha256=np.asarray(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()))
    for branch,(pos,neg) in pairs.items():
        for name,indices in (("anchor",anchors),("positive",order[pos]),("negative",order[neg])):
            result[branch+"_"+name+"_index"]=indices.astype(np.int64)
            result[branch+"_"+name+"_row"]=rows[indices].astype(np.int64)
    return result


def fit_one(feat_train,p0_train,label_train,room_train,row_train,head,branch,seed,base_ops,triplets=None,device="cuda:0"):
    require(branch in BRANCHES,"unregistered branch")
    h=base_ops.prepare_head(head,device); q=base_ops.tensor(feat_train,device).detach(); p0=base_ops.tensor(p0_train,device).detach()
    require(q.shape == (len(p0),D),"feature/p0 axes mismatch"); base_ops.finite(q,"nonfinite training features"); base_ops.check_p0(p0)
    unit_rows(q)
    labels=np.asarray(label_train); rooms=np.asarray(room_train); rows=np.asarray(row_train)
    w=base_ops.training_weights(labels,rooms)
    require(labels.shape == rows.shape == (len(q),),"feature/label/row axes mismatch")
    y=torch.as_tensor(labels.copy(),dtype=torch.long,device=device)
    require((p0.gather(1,y[:,None]) > 0).all(),"legal training target has p0=0")
    base_ids=np.flatnonzero(h["base_mask"].cpu().numpy()); wb=base_ops.training_weights(labels,rooms,base_ids)
    weights,base_weights=base_ops.tensor(w,device),base_ops.tensor(wb,device)
    if triplets is None: triplets=prepare_triplets(feat_train,labels,rooms,rows)
    require(np.array_equal(triplets["label"],labels) and np.array_equal(triplets["room"],rooms) and np.array_equal(triplets["row"],rows),"triplet identity mismatch")
    digest=hashlib.sha256(np.ascontiguousarray(np.asarray(feat_train,np.float64)).tobytes()).hexdigest()
    require(str(triplets["feature_sha256"]) == digest,"triplet features changed")
    if branch != "ce_only":
        ai,pi,ni=(torch.as_tensor(triplets[branch+"_"+key+"_index"],dtype=torch.long,device=device) for key in ("anchor","positive","negative"))
        metric_weight=base_ops.tensor(triplets["metric_weight"],device)
    scaler,featuremap=base_ops.make_scaler_featuremap(q.cpu().numpy(),seed)
    p,projection=base_ops.make_projection(h,"unconstrained",seed)
    mu,scale,u,pt=(base_ops.tensor(v,device) for v in (scaler["mu"],scaler["s"],featuremap["U"],p))
    z=torch.tanh(((q-mu)/scale)@u).detach(); baseline=base_ops.head_logits(q,h).detach()
    initial_parity=base_ops.head_parity(q[:16],h)
    a=torch.zeros((WIDTH,D),dtype=torch.float64,device=device,requires_grad=True)
    optimizer=torch.optim.Adam([a],lr=.01,betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False)
    trace=[]
    for step in range(STEPS+1):
        optimizer.zero_grad(set_to_none=True)
        ap=a@pt; delta=scale*z@ap; adapted=q+delta; difference=base_ops.head_logits(adapted,h)-baseline
        base_ops.finite(delta,"nonfinite training delta"); base_ops.finite(difference,"nonfinite logit difference")
        normalized=unit_rows(adapted)
        logp=base_ops.anchor_log_probs(p0,difference)
        terms=base_ops.objective(logp,p0,y,weights,base_weights,ap,"unconstrained")
        for value in terms: base_ops.finite(value,"nonfinite CE/reg diagnostics")
        metric=torch.zeros((),dtype=torch.float64,device=device)
        if branch != "ce_only":
            losses=F.triplet_margin_loss(normalized[ai],normalized[pi],normalized[ni],margin=1.,p=2,eps=1e-6,swap=False,reduction="none")
            metric=(metric_weight*losses).sum()
        loss=terms[0] if branch == "ce_only" else terms[0]+metric
        base_ops.finite(metric,"nonfinite triplet loss"); base_ops.finite(loss,"nonfinite total loss")
        loss.backward(); base_ops.finite(a.grad,"nonfinite gradient"); base_ops.finite(a,"nonfinite A")
        entry=dict(step=step,loss=float(loss.detach().cpu()),ce=float(terms[1].detach().cpu()),reg=float(terms[2].detach().cpu()),
                   kl=float(terms[3].detach().cpu()),triplet=float(metric.detach().cpu()),maxgrad=float(a.grad.abs().max().cpu()),
                   grad_norm=float(a.grad.norm().cpu()),a_norm=float(a.detach().norm().cpu()),ap_norm=float(ap.detach().norm().cpu()))
        require(all(np.isfinite(v) for v in entry.values()),"nonfinite trace"); trace.append(entry)
        if step < STEPS:
            optimizer.step(); base_ops.finite(a,"nonfinite Adam result")
    state=dict(A=a.detach().cpu().numpy().copy(),mu=scaler["mu"].copy(),s=scaler["s"].copy(),U=featuremap["U"].copy(),P=p.copy(),
               branch=str(branch),seed=int(seed),head_order=h["order"].cpu().numpy().copy())
    diagnostics=dict(initial=trace[0].copy(),final=trace[-1].copy(),maxgrad=max(t["maxgrad"] for t in trace),updates=STEPS,
                     dtype="float64",residual_feature_seed=int(seed),head_frozen=True,nominal_parameters=WIDTH*D,
                     base_logit_drift_max=float(difference[:,h["base_mask"]].detach().abs().max().cpu()),
                     head_parity_initial_maxabs=initial_parity,head_parity_final_maxabs=base_ops.head_parity(adapted.detach()[:16],h),
                     training_class_mass=np.bincount(labels,weights=w,minlength=CLASSES),eligible_classes=triplets["eligible_classes"].copy(),
                     excluded_classes=triplets["excluded_classes"].copy(),metric_anchor_count=len(triplets["anchor_index"]),
                     metric_class_mass=np.bincount(labels[triplets["anchor_index"]],weights=triplets["metric_weight"],minlength=CLASSES))
    return dict(state=state,scaler=scaler,featuremap=featuremap,projection=projection,trace=trace,diagnostics=diagnostics)


def predict(feat,p0,state,head,base_ops):
    return base_ops.predict(feat,p0,state,head)
