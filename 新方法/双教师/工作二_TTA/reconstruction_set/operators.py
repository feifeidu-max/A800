"""N17 fixed room reconstruction operators. Training arrays only; no file I/O."""
import numpy as np
import torch

D, C = 256, 57
BRANCHES = ("class_mean", "shared", "pooled", "raw_FRN", "room_mean",
            "room_average", "room_best", "shuffled_room", "room_worst")


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def _finite(x, message):
    require(np.isfinite(x).all(), message)


def _moments(x):
    mu = x.mean(0); centered = x-mu
    return mu, centered.T@centered/len(x), x.T@x/len(x)


def prepare_stats(feat_train, labels_train, rooms_train, row_train, canonical_class=None):
    """Return flat NumPy arrays; group rows are actual unique bank row identities."""
    x = np.asarray(feat_train, np.float64); y = np.asarray(labels_train)
    rooms = np.asarray(rooms_train); rows = np.asarray(row_train)
    require(x.ndim == 2 and x.shape[1] == D and len(x), "feature shape mismatch")
    require(y.shape == rooms.shape == rows.shape == (len(x),), "training axes mismatch")
    require(y.dtype.kind in "iu" and np.array_equal(np.unique(y), np.arange(C)), "all 57 training classes required")
    require(rows.dtype.kind in "iu" and (rows >= 0).all() and len(np.unique(rows)) == len(rows), "unique nonnegative training rows required")
    require(rooms.dtype.kind in "US", "room IDs must be strings")
    rooms = rooms.astype(str); _finite(x, "nonfinite training features")
    canonical = np.arange(C) if canonical_class is None else np.asarray(canonical_class)
    require(canonical.shape == (C,) and canonical.dtype.kind in "iu" and np.array_equal(np.sort(canonical), np.arange(C)), "canonical class map must be a permutation")
    real = []; shuffled = []; class_means = []; covs = []; raw = []; groups = [0]
    weights = np.zeros(len(x), np.float64); sorted_index = np.argsort(rows, kind="stable")
    for c in range(C):
        ci = sorted_index[y[sorted_index] == c]; names, counts = np.unique(rooms[ci], return_counts=True)
        room_values = []
        for name, count in zip(names, counts):
            selected = ci[rooms[ci] == name]; mu, cov, moment = _moments(x[selected])
            real.append((c, name, selected, mu, cov, moment)); room_values.append((mu, cov, moment))
            weights[selected] = 1./(C*len(names)*count)
        mean = np.mean([v[0] for v in room_values], axis=0)
        mixture = np.mean([v[1]+np.outer(v[0]-mean, v[0]-mean) for v in room_values], axis=0)
        class_means.append(mean); covs.append(mixture); raw.append(np.mean([v[2] for v in room_values], axis=0))
        permuted = np.random.Generator(np.random.PCG64(20261107+int(canonical[c]))).permutation(ci)
        start = 0
        for name, count in zip(names, counts):
            selected = permuted[start:start+count]; mu, cov, moment = _moments(x[selected])
            shuffled.append((c, name, selected, mu, cov, moment)); start += count
        groups.append(len(real))
    shared = np.mean(covs, axis=0); tau = np.trace(shared)/D
    require(np.isfinite(tau) and tau > 0, "training tau must be positive and finite")
    require(np.max(np.abs(np.bincount(y, weights=weights, minlength=C)-1./C)) <= 1e-12, "class-room-point weights invalid")
    result = dict(class_mean=np.asarray(class_means), class_cov=np.asarray(covs), rawmoment=np.asarray(raw),
                  shared_cov=shared, tau=np.asarray(tau), class_count=np.bincount(y, minlength=C),
                  class_room_count=np.diff(groups), class_group_offsets=np.asarray(groups, np.int64),
                  canonical_class=canonical.astype(np.int64), train_rows=rows.copy(), point_weight=weights)
    for prefix, data in (("real", real), ("shuffle", shuffled)):
        result[prefix+"_class"] = np.asarray([v[0] for v in data], np.int64)
        result[prefix+"_room"] = np.asarray([v[1] for v in data])
        result[prefix+"_count"] = np.asarray([len(v[2]) for v in data], np.int64)
        result[prefix+"_row_offsets"] = np.r_[0, np.cumsum(result[prefix+"_count"])]
        result[prefix+"_rows"] = np.concatenate([rows[v[2]] for v in data])
        for index, field in ((3, "mean"), (4, "cov"), (5, "rawmoment")):
            result[prefix+"_"+field] = np.asarray([v[index] for v in data])
    return result


def psd_eigh(matrices, device="cpu"):
    """Reject PSD/symmetry violations beyond 1e-10 relative; no jitter or truncation."""
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    a = torch.as_tensor(matrices, dtype=torch.float64, device=device)
    require(a.ndim == 3 and a.shape[-2:] == (D, D), "PSD matrix shape mismatch")
    require(torch.isfinite(a).all(), "nonfinite covariance")
    scale = a.abs().amax(dim=(-1, -2))
    symmetry = (a-a.transpose(-1, -2)).abs().amax(dim=(-1, -2))/torch.where(scale > 0, scale, torch.ones_like(scale))
    require((symmetry <= 1e-10).all(), "covariance symmetry tolerance exceeded")
    with torch.no_grad():
        values, vectors = torch.linalg.eigh((a+a.transpose(-1, -2))*.5)
        require(torch.isfinite(values).all() and torch.isfinite(vectors).all(), "nonfinite eigensystem")
        negative = (-values[:, 0]).clamp_min(0); spectral = values.abs().amax(dim=-1)
        relative = negative/torch.where(spectral > 0, spectral, torch.ones_like(spectral))
        require((relative <= 1e-10).all(), "negative eigenvalue exceeds relative PSD tolerance")
        diagnostics = dict(psd_negative_max=negative.cpu().numpy(), psd_negative_relative=relative.cpu().numpy(),
                           symmetry_relative=symmetry.cpu().numpy(), eigen_min_before=values[:, 0].cpu().numpy())
        return values.clamp_min(0).cpu().numpy(), vectors.cpu().numpy(), diagnostics


def fit_models(stats, device="cuda:0"):
    """One float64 eigensolve batch; flat model dictionary can use savez, no pickle."""
    tau = float(stats["tau"]); require(np.isfinite(tau) and tau > 0, "invalid tau")
    g = len(stats["real_count"])
    matrices = np.concatenate((stats["shared_cov"][None], stats["class_cov"], stats["rawmoment"], stats["real_cov"], stats["shuffle_cov"]))
    values, vectors, diagnostic = psd_eigh(matrices, device=device)
    result = dict(eigval=values, eigvec=vectors, tau=np.asarray(tau), device=str(device), branches=np.asarray(BRANCHES),
                  shared_index=np.asarray(0, np.int64), pooled_index=np.arange(1, 1+C), raw_index=np.arange(1+C, 1+2*C),
                  real_index=np.arange(1+2*C, 1+2*C+g), shuffle_index=np.arange(1+2*C+g, 1+2*C+2*g),
                  class_mean=stats["class_mean"].copy(), real_mean=stats["real_mean"].copy(), shuffle_mean=stats["shuffle_mean"].copy())
    for key in ("canonical_class", "class_count", "class_room_count", "class_group_offsets", "train_rows", "point_weight",
                "class_cov", "shared_cov", "rawmoment", "real_cov", "shuffle_cov"):
        result[key] = stats[key].copy()
    for prefix in ("real", "shuffle"):
        for field in ("class", "room", "count", "row_offsets", "rows"):
            result[prefix+"_"+field] = stats[prefix+"_"+field].copy()
    result.update(diagnostic)
    result["maximum_psd_negative"] = np.asarray(diagnostic["psd_negative_max"].max())
    result["maximum_psd_negative_relative"] = np.asarray(diagnostic["psd_negative_relative"].max())
    result["maximum_symmetry_relative"] = np.asarray(diagnostic["symmetry_relative"].max())
    return result


def _errors(feat, models):
    device = str(models["device"]); x = torch.as_tensor(feat, dtype=torch.float64, device=device)
    require(x.ndim == 2 and x.shape[1] == D and len(x), "query feature shape mismatch")
    require(torch.isfinite(x).all(), "nonfinite query feature")
    tau = float(models["tau"]); require(np.isfinite(tau) and tau > 0, "invalid model tau")
    def t(key): return torch.as_tensor(models[key], dtype=torch.float64, device=device)
    means = t("class_mean"); values = t("eigval"); vectors = t("eigvec")
    require(torch.isfinite(values).all() and (values >= 0).all() and torch.isfinite(vectors).all(), "invalid model eigensystem")
    def residual(index, centers):
        idx = torch.as_tensor(index, dtype=torch.long, device=device).reshape(-1)
        v = vectors[idx]; w = tau/(values[idx]+tau)
        rotated = torch.matmul(x.unsqueeze(0), v)-torch.matmul(centers.unsqueeze(1), v)
        return (rotated*w[:, None, :]).square().sum(-1).T
    with torch.no_grad():
        class_mean = (x[:, None, :]-means[None, :, :]).square().sum(-1)
        shared_index = int(models["shared_index"]); v = vectors[shared_index]; w = tau/(values[shared_index]+tau)
        shared = (((x@v)[:, None, :]-(means@v)[None, :, :])*w).square().sum(-1)
        pooled = residual(models["pooled_index"], means)
        raw = residual(models["raw_index"], torch.zeros_like(means))
        real_means = t("real_mean"); real = residual(models["real_index"], real_means)
        shuffled = residual(models["shuffle_index"], t("shuffle_mean"))
        room_mean = (x[:, None, :]-real_means[None, :, :]).square().sum(-1)
        offsets = np.asarray(models["class_group_offsets"]); worst = []; average = []; best = []; shuffled_worst = []; mean_worst = []
        for c in range(C):
            start, end = map(int, offsets[c:c+2]); require(end > start, "class has no reconstruction group")
            part = real[:, start:end]
            worst.append(part.max(1).values); average.append(part.mean(1)); best.append(part.min(1).values)
            shuffled_worst.append(shuffled[:, start:end].max(1).values); mean_worst.append(room_mean[:, start:end].max(1).values)
        error = torch.stack((class_mean, shared, pooled, raw, torch.stack(mean_worst, 1),
                             torch.stack(average, 1), torch.stack(best, 1), torch.stack(shuffled_worst, 1), torch.stack(worst, 1)))
        require(torch.isfinite(error).all() and (error >= 0).all(), "nonfinite reconstruction error")
        return error


def score(feat, models):
    """Nine non-source scores, ordered by BRANCHES; [9,N,57] NumPy float64."""
    return (-_errors(feat, models)/(D*float(models["tau"]))).cpu().numpy()


def predict(feat, p0, models):
    """Ten float64 probabilities; also preserve an original-dtype source copy."""
    original = np.asarray(p0)
    require(original.dtype.kind == "f", "p0 must be floating point")
    source = original.astype(np.float64, copy=True)
    require(source.ndim == 2 and source.shape[1] == C and len(source), "p0 shape mismatch")
    _finite(source, "nonfinite p0")
    require((source >= 0).all() and (np.abs(source.sum(1)-1.) <= 1e-5).all(), "invalid p0 probabilities")
    error = _errors(feat, models); require(error.shape[1] == len(source), "query/p0 axes mismatch")
    scores = -error/(D*float(models["tau"]))
    with torch.no_grad():
        p = torch.as_tensor(source, dtype=torch.float64, device=scores.device)
        log0 = torch.where(p > 0, p.log(), torch.full_like(p, -torch.inf))
        logp = log0[None]+scores
        probabilities = (logp-torch.logsumexp(logp, dim=-1, keepdim=True)).exp().cpu().numpy()
        pure = torch.softmax(scores, dim=-1).cpu().numpy()
    prob = np.concatenate((source.copy()[None], probabilities), axis=0)
    _finite(prob, "nonfinite predicted probability")
    require(prob[0].tobytes() == source.tobytes(), "source branch copy failed")
    return dict(prob=prob, score=scores.cpu().numpy(), error=error.cpu().numpy(), pure_prob=pure,
                branches=np.asarray(("source",)+BRANCHES), source_copy_exact=True,
                source_prob=original.copy(), source_original_dtype=str(original.dtype))
