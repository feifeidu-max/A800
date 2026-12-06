"""N16 frozen-head residual operators; no data discovery, labels I/O, or runner."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

D, C, NB, WIDTH, STEPS = 256, 57, 12, 16, 200
BRANCHES = ("unconstrained", "random_null", "base_KL", "base_null")


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def tensor(value, device="cpu"):
    return torch.as_tensor(value, dtype=torch.float64, device=device)


def finite(value, message):
    require(torch.isfinite(value).all(), message)


def _mlp(x, weights):
    return F.linear(F.relu(F.linear(F.relu(F.linear(x, weights[0])), weights[1])), weights[2]).squeeze(-1)


def prepare_head(head, device="cpu", class_order=None):
    """Accept the eight NPZ arrays or a path; order[new_column] = canonical_column."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if isinstance(head, (str, Path)):
        with np.load(head, allow_pickle=False) as source:
            head = {k: source[k].copy() for k in source.files}
    if "weights_base" in head:
        order = head["order"].detach().cpu().numpy() if class_order is None else class_order
        result = {k: tensor(head[k], device).detach().clone() for k in ("B", "V", "positive", "negative")}
        for kind in ("base", "novel"):
            result["weights_" + kind] = tuple(tensor(w, device).detach().clone() for w in head["weights_" + kind])
        if class_order is not None:
            old = head["order"].detach().cpu().numpy(); inverse = np.argsort(old)
            for key in ("positive", "negative"):
                result[key] = result[key][torch.as_tensor(inverse[np.asarray(order)], device=device)]
    else:
        result = {}
        for kind, key, count in (("B", "base_proto", NB), ("V", "novel_proto", C-NB)):
            value = tensor(head[key], device).detach().clone()
            if kind == "V" and value.shape == (46, D): value = value[1:].clone()
            require(value.shape == (count, D), "prototype shape mismatch")
            finite(value, "nonfinite prototype"); norm = torch.linalg.vector_norm(value, dim=1, keepdim=True)
            require((norm > 0).all(), "zero prototype row")
            result[kind] = value / norm
        for kind, prefix in (("base", "classifier"), ("novel", "classifier_n")):
            weights = tuple(tensor(head[prefix + ".%d.weight" % i], device).detach().clone() for i in (0, 2, 4))
            require(tuple(w.shape for w in weights) == ((D, D), (D, D), (1, D)), "MLP weight shape mismatch")
            for w in weights: finite(w, "nonfinite MLP weight")
            result["weights_" + kind] = weights
        directions = ((result["B"], result["weights_base"]), (result["V"], result["weights_novel"]))
        order = np.arange(C) if class_order is None else np.asarray(class_order)
        for sign, key in ((1, "positive"), (-1, "negative")):
            result[key] = torch.cat([_mlp(sign*v, w) for v, w in directions])[torch.as_tensor(order, device=device)]
    order = np.asarray(order)
    require(order.shape == (C,) and order.dtype.kind in "iu" and np.array_equal(np.sort(order), np.arange(C)), "class_order must be a permutation")
    result["order"] = torch.as_tensor(order.copy(), dtype=torch.long, device=device)
    result["base_mask"] = result["order"] < NB
    for key in ("B", "V", "positive", "negative"): finite(result[key], "nonfinite prepared head")
    return result


load_head = prepare_head


def head_logits(feat, head, direct=False):
    """Fixed source head; direct=True independently expands the actual class MLP."""
    q = tensor(feat, head["B"].device)
    require(q.ndim == 2 and q.shape[1] == D, "feature shape mismatch")
    tb = q @ head["B"].T
    tn = (q - tb @ head["B"]) @ head["V"].T
    if direct:
        b = _mlp(tb[..., None] * head["B"], head["weights_base"])
        n = _mlp(tn[..., None] * head["V"], head["weights_novel"])
        return torch.cat((b, n), 1)[:, head["order"]]
    t = torch.cat((tb, tn), 1)[:, head["order"]]
    return F.relu(t)*head["positive"] + F.relu(-t)*head["negative"]


def head_parity(feat, head):
    with torch.no_grad():
        compressed, direct = head_logits(feat, head), head_logits(feat, head, direct=True)
        finite(direct, "direct head is nonfinite")
        err = (compressed-direct).abs()
        require((err <= 1e-10 + 1e-10*direct.abs()).all(), "direct/two-ray head parity failed")
        return float(err.max().cpu())


def make_projection(head, branch, seed):
    require(branch in BRANCHES and seed in (42, 43), "unregistered branch/seed")
    b = head["B"].detach().cpu().numpy()
    _, singular, vh = np.linalg.svd(b, full_matrices=False)
    rank = int(np.count_nonzero(singular > singular[0]*1e-10))
    pb = np.eye(D) - vh[:rank].T @ vh[:rank]
    diagnostics = dict(rank_B=rank, singular_values=singular.copy(),
                       symmetry_error=float(np.abs(pb-pb.T).max()),
                       idempotence_error=float(np.abs(pb@pb-pb).max()),
                       B_null_error=float(np.abs(b@pb).max()))
    require(max(diagnostics[k] for k in ("symmetry_error", "idempotence_error", "B_null_error")) <= 1e-10, "base projection hard gate failed")
    if branch == "base_null": p = pb
    elif branch == "random_null":
        q, r = np.linalg.qr(np.random.Generator(np.random.PCG64(20261107+seed)).standard_normal((D, rank)))
        q *= np.where(np.diag(r) < 0, -1., 1.)
        p = np.eye(D)-q@q.T
    else: p = np.eye(D)
    diagnostics.update(output_dimension=D-rank if branch.endswith("null") else D,
                       nominal_parameters=WIDTH*D,
                       effective_parameters=WIDTH*(D-rank if branch.endswith("null") else D),
                       projection_symmetry_error=float(np.abs(p-p.T).max()),
                       projection_idempotence_error=float(np.abs(p@p-p).max()))
    require(max(diagnostics["projection_symmetry_error"], diagnostics["projection_idempotence_error"]) <= 1e-10, "projection hard gate failed")
    return p, diagnostics


def make_scaler_featuremap(feat_train, seed):
    q = tensor(feat_train); require(q.ndim == 2 and q.shape[1] == D and len(q), "training feature shape")
    finite(q, "nonfinite training features"); mu = q.mean(0); s = ((q-mu).square().mean()).sqrt()
    require(torch.isfinite(s) and s > 0, "training-only shared scale must be positive")
    u, r = np.linalg.qr(np.random.Generator(np.random.PCG64(seed)).standard_normal((D, WIDTH)))
    u *= np.where(np.diag(r) < 0, -1., 1.)
    return dict(mu=mu.numpy().copy(), s=np.asarray(s.item())), dict(U=u, seed=int(seed))


def training_weights(labels, rooms, classes=None):
    y, rooms = np.asarray(labels), np.asarray(rooms)
    require(y.ndim == 1 and y.dtype.kind in "iu" and rooms.shape == y.shape and len(y), "training label/room axes")
    require(np.all((y >= 0) & (y < C)), "training label out of range")
    classes = np.arange(C) if classes is None else np.asarray(classes)
    require(len(classes) and len(np.unique(classes)) == len(classes), "invalid weight classes")
    w = np.zeros(len(y), np.float64)
    for c in classes:
        rows = np.flatnonzero(y == c); require(len(rows), "missing training class")
        _, inverse, counts = np.unique(rooms[rows], return_inverse=True, return_counts=True)
        w[rows] = 1. / (len(classes)*len(counts)*counts[inverse])
    require(np.isfinite(w).all() and abs(w.sum()-1.) < 1e-12, "invalid training weights")
    return w


def check_p0(p0):
    require(p0.ndim == 2 and p0.shape[1] == C and len(p0), "p0 shape mismatch")
    finite(p0, "nonfinite p0")
    require((p0 >= 0).all() and ((p0.sum(1)-1).abs() <= 1e-5).all(), "p0 must be nonnegative and sum to one within 1e-5")


def anchor_log_probs(p0, difference):
    """No epsilon; absent source classes remain absent in the normalized update."""
    log0 = torch.where(p0 > 0, p0.log(), torch.full_like(p0, -torch.inf))
    values = log0 + difference
    return values - torch.logsumexp(values, dim=1, keepdim=True)


def objective(logp, p0, labels, weights, base_weights, ap, branch):
    ce = -(weights*logp.gather(1, labels[:, None]).squeeze(1)).sum()
    reg = .005*ap.square().sum()
    positive = p0 > 0
    log0 = torch.where(positive, p0.log(), torch.zeros_like(p0))
    kl = (base_weights*(p0*(log0-torch.where(positive, logp, torch.zeros_like(logp)))).sum(1)).sum()
    return ce + reg + (kl if branch == "base_KL" else 0.), ce, reg, kl


def fit_one(feat_train, p0_train, label_train, room_train, head, branch, seed, device="cuda:0"):
    """200 fixed float64 full-batch Adam updates; no held labels are accepted."""
    h = prepare_head(head, device); q = tensor(feat_train, device).detach(); p0 = tensor(p0_train, device).detach()
    require(q.shape == (len(p0), D), "feature/p0 axes mismatch"); finite(q, "nonfinite training features"); check_p0(p0)
    labels = np.asarray(label_train); w = training_weights(labels, room_train)
    require(labels.shape == (len(q),), "feature/label axes mismatch")
    y = torch.as_tensor(labels.copy(), dtype=torch.long, device=device)
    require((p0.gather(1, y[:, None]) > 0).all(), "legal training target has p0=0")
    base_ids = np.flatnonzero(h["base_mask"].cpu().numpy()); wb = training_weights(labels, room_train, base_ids)
    weights, base_weights = tensor(w, device), tensor(wb, device)
    scaler, featuremap = make_scaler_featuremap(q.cpu().numpy(), seed); p, projection = make_projection(h, branch, seed)
    mu, scale, u, pt = (tensor(value, device) for value in (scaler["mu"], scaler["s"], featuremap["U"], p))
    z = torch.tanh(((q-mu)/scale)@u).detach(); baseline = head_logits(q, h).detach()
    initial_parity = head_parity(q[:16], h)
    a = torch.zeros((WIDTH, D), dtype=torch.float64, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([a], lr=.01, betas=(.9, .999), eps=1e-8, weight_decay=0., foreach=False)
    trace = []
    for step in range(STEPS+1):
        optimizer.zero_grad(set_to_none=True)
        ap = a@pt; delta = scale*z@ap; difference = head_logits(q+delta, h)-baseline
        finite(delta, "nonfinite training delta"); finite(difference, "nonfinite logit difference")
        logp = anchor_log_probs(p0, difference)
        terms = objective(logp, p0, y, weights, base_weights, ap, branch)
        for value in terms: finite(value, "nonfinite training loss")
        terms[0].backward(); finite(a.grad, "nonfinite gradient"); finite(a, "nonfinite A")
        entry = dict(step=step, **{k: float(v.detach().cpu()) for k, v in zip(("loss", "ce", "reg", "kl"), terms)},
                     maxgrad=float(a.grad.abs().max().cpu()), grad_norm=float(a.grad.norm().cpu()),
                     a_norm=float(a.detach().norm().cpu()), ap_norm=float(ap.detach().norm().cpu()))
        require(all(np.isfinite(v) for v in entry.values()), "nonfinite trace")
        trace.append(entry)
        if step < STEPS:
            optimizer.step(); finite(a, "nonfinite Adam result")
    state = dict(A=a.detach().cpu().numpy().copy(), mu=scaler["mu"].copy(), s=scaler["s"].copy(),
                 U=featuremap["U"].copy(), P=p.copy(), branch=str(branch), seed=int(seed), head_order=h["order"].cpu().numpy().copy())
    drift = float(difference[:, h["base_mask"]].detach().abs().max().cpu())
    if branch == "base_null": require(drift <= 1e-9, "base-null raw-logit drift hard gate failed")
    diagnostics = dict(initial=trace[0].copy(), final=trace[-1].copy(), maxgrad=max(t["maxgrad"] for t in trace),
                       base_logit_drift_max=drift, head_parity_initial_maxabs=initial_parity,
                       head_parity_final_maxabs=head_parity((q+delta.detach())[:16], h),
                       updates=STEPS, dtype="float64", residual_feature_seed=int(seed), head_frozen=True,
                       training_class_mass=np.bincount(labels, weights=w, minlength=C),
                       base_kl_class_mass=np.bincount(labels, weights=wb, minlength=C))
    return dict(state=state, scaler=scaler, featuremap=featuremap, projection=projection, trace=trace, diagnostics=diagnostics)


def predict(feat, p0, state, head):
    """Return NumPy probabilities/delta; zero A explicitly copies the source bytes."""
    device = head["B"].device if "B" in head else "cpu"
    h = prepare_head(head, device)
    with torch.no_grad():
        q, source = tensor(feat, device), tensor(p0, device)
        require(q.shape == (len(source), D), "prediction feature/p0 axes mismatch"); finite(q, "nonfinite prediction features"); check_p0(source)
        require(np.array_equal(np.asarray(state["head_order"]), h["order"].cpu().numpy()), "state/head class order mismatch")
        a, mu, scale, u, p = (tensor(state[k], device) for k in ("A", "mu", "s", "U", "P"))
        require(a.shape == (WIDTH, D) and mu.shape == (D,) and scale.numel() == 1 and u.shape == (D, WIDTH) and p.shape == (D, D), "state shape mismatch")
        for value in (a, mu, scale, u, p): finite(value, "nonfinite prediction state")
        require(scale > 0, "prediction scale must be positive")
        delta = scale*torch.tanh(((q-mu)/scale)@u)@(a@p)
        difference = head_logits(q+delta, h)-head_logits(q, h)
        finite(delta, "nonfinite prediction delta"); finite(difference, "nonfinite prediction difference")
        zero = not bool(torch.count_nonzero(a))
        probability = (p0.detach().cpu().numpy().copy() if isinstance(p0, torch.Tensor) else np.asarray(p0).copy()) if zero else anchor_log_probs(source, difference).exp().cpu().numpy()
        require(np.isfinite(probability).all(), "nonfinite prediction probability")
        drift = difference[:, h["base_mask"]].cpu().numpy()
        maximum = float(np.abs(drift).max())
        if str(state["branch"]) == "base_null": require(maximum <= 1e-9, "prediction base-null raw-logit drift hard gate failed")
        return dict(prob=probability, delta=delta.cpu().numpy(), base_logit_drift=drift,
                    base_logit_drift_max=maximum, zero_anchor_exact=zero,
                    logit_difference=difference.cpu().numpy())
