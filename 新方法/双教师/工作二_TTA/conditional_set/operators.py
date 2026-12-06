"""N18 fixed label-relation set attention. Train-array-only API, no data discovery."""
import numpy as np
import torch

D, WIDTH, CLASSES, STEPS = 256, 16, 57, 256
BRANCHES = ("relation_main", "label_blind", "relation_shuffle", "pair_only")
PARAMETERS = ("E", "WQ", "WK", "WV", "alpha", "beta")
TOKEN_KEYS = ("token_mean", "token_label", "token_room", "token_member_rows",
              "token_member_offsets", "token_min_row", "room_names")


def require(ok, message):
    if not bool(ok): raise ValueError(message)


def tensor(value, device="cpu"):
    return torch.as_tensor(value, dtype=torch.float64, device=device)


def finite(value, message):
    require(torch.isfinite(value).all(), message)


def check_p0(p0):
    require(p0.ndim == 2 and p0.shape[1] == CLASSES and len(p0), "p0 shape mismatch")
    require(np.isfinite(p0).all() and (p0 >= 0).all(), "nonfinite or negative p0")
    require((np.abs(p0.sum(1)-1) <= 1e-5).all(), "p0 row sum outside tolerance")


def prepare_fold(feat_train, p0_train, label_train, rooms_train, row_train):
    x = np.asarray(feat_train, np.float64); p0 = np.asarray(p0_train)
    y, rooms, rows = np.asarray(label_train), np.asarray(rooms_train), np.asarray(row_train)
    require(x.ndim == 2 and x.shape[1] == D and len(x), "training feature shape mismatch")
    require(y.shape == rooms.shape == rows.shape == (len(x),) and p0.shape == (len(x), CLASSES), "training axes mismatch")
    require(y.dtype.kind in "iu" and np.array_equal(np.unique(y), np.arange(CLASSES)), "all 57 context classes required")
    require(rooms.dtype.kind in "US" and rows.dtype.kind in "iu" and (rows >= 0).all() and len(np.unique(rows)) == len(rows), "invalid room/unique bank rows")
    require(np.isfinite(x).all(), "nonfinite training features"); check_p0(p0)
    rooms = rooms.astype(str); mu = x.mean(0); scale = np.sqrt(np.mean((x-mu)**2))
    require(np.isfinite(scale) and scale > 0, "training-only shared scale must be positive")
    names = np.unique(rooms); groups = []
    for room in names:
        for c in np.unique(y[rooms == room]):
            indices = np.flatnonzero((rooms == room)&(y == c)); indices = indices[np.argsort(rows[indices], kind="stable")]
            groups.append((str(room), int(rows[indices[0]]), int(c), indices))
    groups.sort(key=lambda g: (g[0], g[1]))
    token_room = np.asarray([g[0] for g in groups]); token_label = np.asarray([g[2] for g in groups], np.int64)
    class_room_count = np.bincount(token_label, minlength=CLASSES)
    eligible = [i for i,r in enumerate(names) if np.array_equal(np.unique(token_label[token_room != r]), np.arange(CLASSES))]
    require(len(eligible), "no eligible whole query room")
    query = []; context = []; qo = [0]; co = [0]
    for i in eligible:
        qi = np.flatnonzero(rooms == names[i]); qi = qi[np.argsort(rows[qi], kind="stable")]
        ci = np.flatnonzero(token_room != names[i])
        require(np.array_equal(np.unique(token_label[ci]), np.arange(CLASSES)), "episode context lacks class")
        query.extend(qi.tolist()); context.extend(ci.tolist()); qo.append(len(query)); co.append(len(context))
    supervised = np.zeros(len(x), bool); supervised[query] = True
    eligible_classes = np.unique(y[supervised]); weights = np.zeros(len(x), np.float64)
    for c in eligible_classes:
        ci = np.flatnonzero(supervised&(y == c)); _, inverse, counts = np.unique(rooms[ci], return_inverse=True, return_counts=True)
        weights[ci] = 1./(len(eligible_classes)*len(counts)*counts[inverse])
    require(abs(weights.sum()-1) < 1e-12, "eligible point weights do not sum to one")
    require((p0[np.flatnonzero(supervised), y[supervised]] > 0).all(), "eligible legal target has p0=0")
    member_count = np.asarray([len(g[3]) for g in groups], np.int64)
    return dict(feat=x.copy(), p0=p0.copy(), label=y.astype(np.int64), room=rooms.copy(), row=rows.astype(np.int64),
                mu=mu, s=np.asarray(scale), token_mean=np.asarray([x[g[3]].mean(0) for g in groups]),
                token_label=token_label, token_room=token_room, token_min_row=np.asarray([g[1] for g in groups], np.int64),
                token_member_rows=np.concatenate([rows[g[3]] for g in groups]), token_member_offsets=np.r_[0,np.cumsum(member_count)],
                room_names=names, class_room_count=class_room_count, eligible_room_index=np.asarray(eligible,np.int64),
                excluded_room_index=np.setdiff1d(np.arange(len(names)),eligible), eligible_classes=eligible_classes,
                query_weight=weights, query_index=np.asarray(query,np.int64), query_offsets=np.asarray(qo,np.int64),
                context_token_index=np.asarray(context,np.int64), context_token_offsets=np.asarray(co,np.int64))


def make_schedule(data, seed):
    require(seed in (42,43), "unregistered residual feature seed")
    rng = np.random.Generator(np.random.PCG64(seed)); eligible = np.asarray(data["eligible_room_index"])
    result = []
    while len(result) < STEPS: result.extend(rng.permutation(eligible).tolist())
    return np.asarray(result[:STEPS],np.int64)


def sattolo(count, seed):
    require(count > 1, "relation permutation needs at least two tokens")
    rng = np.random.Generator(np.random.PCG64(seed)); order = np.arange(count)
    for i in range(count-1,0,-1):
        j = int(rng.integers(0,i)); order[i],order[j] = order[j],order[i]
    require(np.all(order != np.arange(count)), "Sattolo fixed point")
    return order


def relation_matrix(labels, branch, seed, room_ordinal=None, device="cpu"):
    require(branch in BRANCHES, "unregistered branch"); labels = np.asarray(labels)
    permutation = np.arange(len(labels))
    if branch == "relation_shuffle":
        permutation = sattolo(len(labels), 20261107+seed+(0 if room_ordinal is None else int(room_ordinal)))
    used = labels[permutation]
    r = (used[:,None] == used[None,:]) if branch in ("relation_main","relation_shuffle") else np.zeros((len(labels),len(labels)),bool)
    return tensor(r,device), permutation


def init_parameters(seed, device="cpu"):
    require(seed in (42,43), "unregistered residual feature seed")
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    rng=np.random.Generator(np.random.PCG64(seed))
    values=dict(E=rng.standard_normal((D,WIDTH))/np.sqrt(D), WQ=np.eye(WIDTH), WK=np.eye(WIDTH), WV=np.eye(WIDTH), alpha=np.asarray(0.), beta=np.asarray(np.log(2.)))
    return {k:tensor(v,device).clone().detach().requires_grad_(True) for k,v in values.items()}


def normalized(value):
    return value/torch.sqrt(value.square().sum(-1,keepdim=True)+1e-12)


def set_scores(query, support, labels, params, relation, branch):
    """query/support are already standardized; no query-query term."""
    h=torch.tanh(support@params["E"]); q,k,v=(h@params[key] for key in ("WQ","WK","WV"))
    if branch == "pair_only": z=torch.tanh(h+v)
    else:
        attention=torch.softmax(q@k.T/np.sqrt(WIDTH)+params["beta"]*relation,dim=-1)
        z=torch.tanh(h+attention@v)
    hq=torch.tanh(query@params["E"])
    read=torch.softmax((hq@params["WQ"])@(z@params["WK"]).T/np.sqrt(WIDTH),dim=-1)
    uq=torch.tanh(hq+read@(z@params["WV"]))
    logits=np.sqrt(WIDTH)*normalized(uq)@normalized(z).T
    labels=torch.as_tensor(labels,dtype=torch.long,device=query.device)
    counts=torch.bincount(labels,minlength=CLASSES)
    require((counts > 0).all(), "57 support output labels required")
    maxima=logits.max(1,keepdim=True).values
    membership=torch.nn.functional.one_hot(labels,num_classes=CLASSES).to(torch.float64)
    return torch.log(torch.exp(logits-maxima)@membership)-torch.log(counts.to(torch.float64))+maxima


def anchor_log_probs(p0, score, alpha):
    log0=torch.where(p0 > 0,p0.log(),torch.full_like(p0,-torch.inf))
    value=log0+alpha*score
    return value-torch.logsumexp(value,dim=-1,keepdim=True)


def fit_one(data, branch, seed, device="cuda:0"):
    require(branch in BRANCHES, "unregistered branch"); params=init_parameters(seed,device)
    schedule=make_schedule(data,seed); eligible=np.asarray(data["eligible_room_index"]); episodes={}
    scaled=(np.asarray(data["feat"])-data["mu"])/data["s"]
    token=(np.asarray(data["token_mean"])-data["mu"])/data["s"]
    for slot,ordinal in enumerate(eligible):
        qi=data["query_index"][data["query_offsets"][slot]:data["query_offsets"][slot+1]]
        ci=data["context_token_index"][data["context_token_offsets"][slot]:data["context_token_offsets"][slot+1]]
        require(np.all(data["token_room"][ci] != data["room_names"][ordinal]), "query room entered context")
        rel,permutation=relation_matrix(data["token_label"][ci],branch,seed,int(ordinal),device)
        episodes[int(ordinal)]=(tensor(scaled[qi],device),tensor(token[ci],device),data["token_label"][ci],rel,
                              tensor(data["p0"][qi],device),torch.as_tensor(data["label"][qi],dtype=torch.long,device=device),
                              tensor(data["query_weight"][qi],device))
    optimizer=torch.optim.Adam(list(params.values()),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False)
    trace=[]
    for step in range(STEPS+1):
        ordinal=int(schedule[min(step,STEPS-1)]); q,support,labels,relation,p0,y,weight=episodes[ordinal]
        optimizer.zero_grad(set_to_none=True); score=set_scores(q,support,labels,params,relation,branch); finite(score,"nonfinite class score")
        logp=anchor_log_probs(p0,score,params["alpha"])
        ce=-len(eligible)*(weight*logp.gather(1,y[:,None]).squeeze(1)).sum()
        reg=.00005*sum(params[k].square().sum() for k in ("E","WQ","WK","WV")); loss=ce+reg
        for value in (ce,reg,loss): finite(value,"nonfinite training loss")
        loss.backward(); gradients=[]
        for key,value in params.items():
            finite(value,"nonfinite parameter")
            if value.grad is not None: finite(value.grad,"nonfinite gradient"); gradients.append(value.grad.reshape(-1))
        grad=torch.cat(gradients)
        trace.append(dict(step=step,room=str(data["room_names"][ordinal]),room_ordinal=ordinal,query_count=len(q),
                          loss=float(loss.detach().cpu()),ce=float(ce.detach().cpu()),reg=float(reg.detach().cpu()),
                          maxgrad=float(grad.abs().max().cpu()),grad_norm=float(grad.norm().cpu()),
                          alpha=float(params["alpha"].detach().cpu()),beta=float(params["beta"].detach().cpu())))
        if step < STEPS:
            optimizer.step()
            for value in params.values(): finite(value,"nonfinite Adam result")
    state={k:v.detach().cpu().numpy().copy() for k,v in params.items()}
    state.update(mu=np.asarray(data["mu"]).copy(),s=np.asarray(data["s"]).copy(),branch=str(branch),seed=int(seed),device=str(device))
    state.update({k:np.asarray(data[k]).copy() for k in TOKEN_KEYS})
    masses=np.bincount(data["label"],weights=data["query_weight"],minlength=CLASSES)
    diagnostics=dict(updates=STEPS,nominal_parameters=sum(v.numel() for v in params.values()),
                     inactive_beta=branch in ("label_blind","pair_only"),initial=trace[0].copy(),final=trace[-1].copy(),
                     maxgrad=max(r["maxgrad"] for r in trace),eligible_classes=np.asarray(data["eligible_classes"]).copy(),
                     eligible_room_index=eligible.copy(),excluded_room_index=np.asarray(data["excluded_room_index"]).copy(),
                     supervised_class_mass=masses,residual_feature_seed=int(seed),dtype="float64")
    require(diagnostics["nominal_parameters"] == 4866,"parameter count mismatch")
    return dict(state=state,trace=trace,diagnostics=diagnostics,episode_schedule=schedule)


def permute_state_classes(state, permutation):
    """permutation[new_class]=old_class; token identities/order stay unchanged."""
    permutation=np.asarray(permutation)
    require(permutation.shape == (CLASSES,) and permutation.dtype.kind in "iu" and np.array_equal(np.sort(permutation),np.arange(CLASSES)),"invalid class permutation")
    result={k:np.asarray(v).copy() if isinstance(v,np.ndarray) else v for k,v in state.items()}
    result["token_label"]=np.argsort(permutation)[np.asarray(state["token_label"])]
    return result


def predict(feat, p0, state):
    source=np.asarray(p0); check_p0(source); device=str(state["device"]); branch=str(state["branch"])
    x=np.asarray(feat,np.float64); require(x.shape == (len(source),D) and np.isfinite(x).all(),"query feature mismatch/nonfinite")
    require(float(state["s"]) > 0 and np.isfinite(state["s"]),"invalid scaler")
    with torch.no_grad():
        params={k:tensor(state[k],device) for k in PARAMETERS}
        for value in params.values(): finite(value,"nonfinite state")
        rel,permutation=relation_matrix(state["token_label"],branch,int(state["seed"]),None,device)
        q=tensor((x-state["mu"])/state["s"],device); support=tensor((state["token_mean"]-state["mu"])/state["s"],device)
        score=set_scores(q,support,state["token_label"],params,rel,branch); finite(score,"nonfinite prediction score")
        zero=float(state["alpha"]) == 0.
        prob=source.copy() if zero else anchor_log_probs(tensor(source,device),score,params["alpha"]).exp().cpu().numpy()
    require(np.isfinite(prob).all(),"nonfinite prediction probabilities")
    return dict(prob=prob,source_prob=source.copy(),source64=source.astype(np.float64),score=score.cpu().numpy(),
                alpha_zero_copy_exact=zero,relation_permutation=permutation,branch=branch)
