"""Sparse local support/label inference, with no query-label input.

The matching X is restricted to vertices of the plan's feasible polytope:
each region selects ONE candidate or null, with integral per-support capacity.
This is NOT a continuous relaxation solver and has no global optimality claim.
The KL/label/feature/null/patch-relation energy is exactly that of plan section
5.5 on this subset. Conditional P updates retain every class and solve the
one-dimensional strictly convex problem, rather than mixing cosine logits.

Geometry uses metre coordinates, origin-anchored half-open windows and voxels.
Oversized windows are split into consecutive, lexicographically ordered groups
of at most max_nodes_per_window regions; no points are discarded. There are no
overlapping windows. Relations across a window/group boundary are omitted.
CPU inference needs only NumPy. A CUDA device uses PyTorch for batched feature
retrieval; aggregation, sparse coordinate descent and decoding remain on CPU.
All timing includes preprocessing; model forward/support encoding is external.

B0 baseline; B1 ordinary kNN probability voting; B2 fixed feature matching plus
an anchored quadratic graph decoder; B3 the joint solver with gamma=0; B4 holds
P=p0 throughout the same number of X sweeps, then solves P; Ours alternates X/P;
C1 runs Ours with support coordinates permuted within each (scene, patch).
"""
from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Tuple

import numpy as np


ARMS = ("baseline", "knn", "graph", "no_structure", "fixed", "joint", "shuffled")
DEFAULT_SETTINGS = {
    "region_size": 0.1,
    "window_size": 0.8,
    "max_nodes_per_window": 64,
    "top_candidates": 6,
    "max_patches_per_class": 8,
    "max_nodes_per_patch": 16,
    "lambda": 0.5,
    "kappa": 0.6,
    "gamma": 0.2,
    "patch_radius": 0.4,
    "graph_radius": 0.3,
    "graph_neighbors": 6,
    "support_capacity": 1,
    "max_rounds": 3,
    "x_sweeps": 2,
    "epsilon": 1e-8,
    "shuffle_seed": 0,
    "knn_k": 3,
    "knn_alpha": 0.25,
    "graph_strength": 0.25,
    "graph_support": 1.0,
    "retrieval_batch_size": 256,
    "aggregation_batch_size": 32768,
    "debug": False,
}


def _settings(settings: dict) -> dict:
    cfg = dict(DEFAULT_SETTINGS)
    settings = dict(settings)
    if "lambda_" in settings:
        if "lambda" in settings:
            raise ValueError("Specify lambda or lambda_, not both")
        settings["lambda"] = settings.pop("lambda_")
    unknown = set(settings) - set(cfg) - {"arms"}
    if unknown:
        raise ValueError("Unknown solver settings: " + ", ".join(sorted(unknown)))
    cfg.update({k: v for k, v in settings.items() if k != "arms"})
    arms = settings.get("arms", ARMS)
    if isinstance(arms, str):
        arms = [arms]
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        raise ValueError("arms must be a nonempty, unique subset of ARMS")
    cfg["arms"] = list(arms)
    ints = ("max_nodes_per_window", "top_candidates", "max_patches_per_class",
            "max_nodes_per_patch", "graph_neighbors", "support_capacity", "max_rounds",
            "x_sweeps", "knn_k", "retrieval_batch_size", "aggregation_batch_size")
    for key in ints:
        if isinstance(cfg[key], bool) or int(cfg[key]) != cfg[key] or cfg[key] < 1:
            raise ValueError(key + " must be a positive integer")
        cfg[key] = int(cfg[key])
    if cfg["max_rounds"] > 3:
        raise ValueError("The protocol permits at most 3 rounds")
    if cfg["max_nodes_per_window"] > 64:
        raise ValueError("The bounded local solver permits at most 64 regions")
    for key in ("region_size", "window_size", "patch_radius", "graph_radius", "epsilon"):
        cfg[key] = float(cfg[key])
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(key + " must be finite and positive")
    if cfg["epsilon"] >= 0.01:
        raise ValueError("epsilon must be smaller than 0.01")
    for key in ("lambda", "kappa", "gamma", "graph_strength", "graph_support", "knn_alpha"):
        cfg[key] = float(cfg[key])
        if not np.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(key + " must be finite and nonnegative")
    if cfg["knn_alpha"] > 1:
        raise ValueError("knn_alpha must be at most one")
    cfg["shuffle_seed"] = int(cfg["shuffle_seed"])
    cfg["debug"] = bool(cfg["debug"])
    return cfg


def _validate(coord, feature, prob, memory):
    for name, value in (("coord", coord), ("feature", feature), ("prob", prob)):
        if not isinstance(value, np.ndarray) or value.ndim != 2:
            raise ValueError(name + " must be a two-dimensional numpy array")
        if not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
            raise ValueError(name + " must be finite numeric data")
    n = len(coord)
    if coord.shape != (n, 3) or feature.shape != (n, 256):
        raise ValueError("Expected coord[N,3] and feature[N,256]")
    if prob.shape[0] != n or prob.shape[1] < 1 or np.any(prob < 0):
        raise ValueError("Expected nonnegative prob[N,C], C >= 1")
    if np.any(prob.sum(axis=1, dtype=np.float64) <= 0):
        raise ValueError("Every probability row needs positive mass")
    required = ("feat", "coord", "label", "patch", "scene")
    if any(k not in memory for k in required):
        raise ValueError("memory requires feat, coord, label, patch, scene")
    if any(not isinstance(memory[k], np.ndarray) for k in required):
        raise ValueError("All memory fields must be numpy arrays")
    m = len(memory["feat"])
    if memory["feat"].shape != (m, 256) or memory["coord"].shape != (m, 3):
        raise ValueError("Expected memory feat[M,256], coord[M,3]")
    if any(memory[k].shape != (m,) for k in ("label", "patch", "scene")):
        raise ValueError("Memory label/patch/scene must have shape [M]")
    for k in ("feat", "coord"):
        if not np.issubdtype(memory[k].dtype, np.number) or not np.isfinite(memory[k]).all():
            raise ValueError("Memory " + k + " must be finite numeric data")
    labels = memory["label"]
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Memory labels must be integer classifier-column indices")
    if np.any(labels < 0) or np.any(labels >= prob.shape[1]):
        raise ValueError("Memory labels outside the full C-class space are not permitted")


def _normalize_copy(feature):
    out = np.array(feature, dtype=np.float32, copy=True)
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    out /= np.maximum(norm, np.finfo(np.float32).tiny)
    return out


def _prepare_memory(memory, cfg):
    """Equal per-class caps, round-robin scenes, spatially spread patch nodes."""
    labels = memory["label"]
    scenes = memory["scene"].astype(str)
    patches = memory["patch"].astype(str)
    groups = {}
    for i in range(len(labels)):
        groups.setdefault((int(labels[i]), scenes[i], patches[i]), []).append(i)
    selected = []
    selected_patch_keys = []
    for label in sorted(set(int(x) for x in labels)):
        by_scene = {}
        for key in sorted(k for k in groups if k[0] == label):
            by_scene.setdefault(key[1], []).append(key)
        scene_keys = sorted(by_scene)
        chosen = []
        depth = 0
        while len(chosen) < cfg["max_patches_per_class"]:
            layer = [by_scene[s][depth] for s in scene_keys if depth < len(by_scene[s])]
            if not layer:
                break
            chosen.extend(layer[:cfg["max_patches_per_class"] - len(chosen)])
            depth += 1
        for key in chosen:
            ids = np.asarray(groups[key], dtype=np.int64)
            xyz = memory["coord"][ids]
            order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))
            if len(order) > cfg["max_nodes_per_patch"]:
                order = order[np.linspace(0, len(order) - 1, cfg["max_nodes_per_patch"], dtype=int)]
            ids = ids[order]
            selected.extend(ids.tolist())
            selected_patch_keys.extend([(key[1], key[2])] * len(ids))
    selected = np.asarray(selected, dtype=np.int64)
    keys = {key: i for i, key in enumerate(sorted(set(selected_patch_keys)))}
    patch = np.asarray([keys[k] for k in selected_patch_keys], dtype=np.int64)
    xyz = np.array(memory["coord"][selected], dtype=np.float64, copy=True)
    shuffled = xyz.copy()
    rng = np.random.RandomState(cfg["shuffle_seed"])
    for h in np.unique(patch):
        ids = np.flatnonzero(patch == h)
        if len(ids) > 1:
            perm = rng.permutation(len(ids))
            if np.array_equal(perm, np.arange(len(ids))):
                perm = np.roll(perm, 1)
            shuffled[ids] = xyz[ids[perm]]
    return {
        "feat": _normalize_copy(memory["feat"][selected]),
        "coord": xyz, "shuffled_coord": shuffled,
        "label": np.array(labels[selected], dtype=np.int64, copy=True),
        "patch": patch, "source_index": selected,
    }


def _aggregate(coord, feature, prob, cfg):
    """Canonical region IDs do not depend on query input order."""
    win = np.floor(np.asarray(coord, dtype=np.float64) / cfg["window_size"]).astype(np.int64)
    vox = np.floor(np.asarray(coord, dtype=np.float64) / cfg["region_size"]).astype(np.int64)
    keys, inverse, counts = np.unique(np.concatenate((win, vox), axis=1), axis=0,
                                      return_inverse=True, return_counts=True)
    r = len(keys)
    xyz = np.empty((r, 3), dtype=np.float64)
    for j in range(3):
        xyz[:, j] = np.bincount(inverse, weights=coord[:, j], minlength=r) / counts
    row_sum = prob.sum(axis=1, dtype=np.float64)
    p0 = np.empty((r, prob.shape[1]), dtype=np.float64)
    for j in range(prob.shape[1]):
        p0[:, j] = np.bincount(inverse, weights=prob[:, j] / row_sum, minlength=r) / counts
    p0 = np.maximum(p0, cfg["epsilon"])
    p0 /= p0.sum(axis=1, keepdims=True)
    # Only one chunk-sized point-feature copy. Aggregates never modify inputs.
    feat = np.zeros((r, 256), dtype=np.float64)
    order = np.argsort(inverse, kind="stable")
    for start in range(0, len(order), cfg["aggregation_batch_size"]):
        ids = order[start:start + cfg["aggregation_batch_size"]]
        rid = inverse[ids]
        first = np.r_[0, np.flatnonzero(np.diff(rid)) + 1]
        chunk = _normalize_copy(feature[ids])
        feat[rid[first]] += np.add.reduceat(chunk, first, axis=0, dtype=np.float64)
    feat = _normalize_copy(feat / counts[:, None])
    # Keys are lexicographically sorted: each physical window is contiguous.
    cuts = np.r_[0, np.flatnonzero(np.any(np.diff(keys[:, :3], axis=0), axis=1)) + 1, r]
    groups = []
    split_windows = 0
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if hi - lo > cfg["max_nodes_per_window"]:
            split_windows += 1
        for start in range(int(lo), int(hi), cfg["max_nodes_per_window"]):
            groups.append(np.arange(start, min(int(hi), start + cfg["max_nodes_per_window"])))
    return {"coord": xyz, "feat": feat, "p0": p0, "counts": counts,
            "inverse": inverse, "groups": groups, "keys": keys,
            "physical_windows": len(cuts) - 1, "split_windows": split_windows}


def _retrieve(qfeat, p0, memory, cfg, device):
    n, m = len(qfeat), len(memory["feat"])
    k = min(cfg["top_candidates"], m)
    candidates = np.empty((n, k), dtype=np.int64)
    distances = np.empty((n, k), dtype=np.float64)
    cuda = device != "cpu"
    if cuda:
        import torch
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("device must be 'cpu' or a torch CUDA device")
        support = torch.as_tensor(memory["feat"], device=dev)
    for start in range(0, n, cfg["retrieval_batch_size"]):
        end = min(n, start + cfg["retrieval_batch_size"])
        if cuda:
            with torch.no_grad():
                sim = (torch.as_tensor(qfeat[start:end], device=dev) @ support.T).cpu().numpy()
        else:
            sim = qfeat[start:end] @ memory["feat"].T
        dist = np.clip((1.0 - sim) * 0.5, 0.0, 1.0)
        ids = np.argpartition(dist, k - 1, axis=1)[:, :k]
        top_labels = p0[start:end].argmax(axis=1)
        for row in range(end - start):
            chosen = ids[row]
            sorted_idx = np.lexsort((chosen, dist[row, chosen]))
            chosen = chosen[sorted_idx]
            if not np.any(memory["label"][chosen] == top_labels[row]):
                own = np.flatnonzero(memory["label"] == top_labels[row])
                if len(own):
                    chosen[-1] = own[np.argmin(dist[row, own])]
            chosen = chosen[np.lexsort((chosen, dist[row, chosen]))]
            candidates[start + row] = chosen
            distances[start + row] = dist[row, chosen]
    return candidates, distances


def _edges(xyz, cfg):
    n = len(xyz)
    distance = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    pairs = set()
    for r in range(n):
        ids = np.flatnonzero((distance[r] <= cfg["graph_radius"]) & (np.arange(n) != r))
        ids = ids[np.argsort(distance[r, ids], kind="stable")[:cfg["graph_neighbors"]]]
        for s in ids:
            pairs.add((min(r, int(s)), max(r, int(s))))
    if not pairs:
        return np.empty((0, 2), dtype=np.int64), np.empty(0), np.empty(0)
    pair = np.asarray(sorted(pairs), dtype=np.int64)
    length = distance[pair[:, 0], pair[:, 1]]
    weight = np.exp(-np.square(length / cfg["graph_radius"]))
    return pair, length, weight


def relation_cost(query_distance, support_distance, same_patch, patch_radius):
    """Equation rho: cross-patch cost is exactly one; never compare origins."""
    return np.where(same_patch, np.minimum(1.0, np.square(
        (np.asarray(query_distance) - np.asarray(support_distance)) / patch_radius)), 1.0)


def _relation_tensor(pair, length, candidates, memory, cfg, shuffled=False):
    k = candidates.shape[1]
    rho = np.zeros((len(pair), k + 1, k + 1), dtype=np.float64)
    if len(pair):
        left, right = candidates[pair[:, 0]], candidates[pair[:, 1]]
        xyz = memory["shuffled_coord" if shuffled else "coord"]
        sd = np.linalg.norm(xyz[left, None, :] - xyz[right[:, None, :]], axis=-1)
        same = memory["patch"][left][:, :, None] == memory["patch"][right[:, None, :]]
        rho[:, :k, :k] = relation_cost(length[:, None, None], sd, same, cfg["patch_radius"])
    return rho


def optimal_probabilities(p0, matched_label, lam, epsilon=1e-8):
    """Exact conditional optimum to numerical precision; -1 means null.

    For q=p0[y], t=P[y], other P[c]=(1-t)*p0[c]/(1-q).
    The unique root is log(t*(1-q)/(q*(1-t))) - lam/(t+eps) = 0.
    Safeguarded vector Newton/bisection keeps the full probability simplex.
    """
    p = np.array(p0, dtype=np.float64, copy=True)
    ids = np.flatnonzero(np.asarray(matched_label) >= 0)
    if not len(ids) or lam == 0 or p.shape[1] == 1:
        return p
    y = np.asarray(matched_label, dtype=np.int64)[ids]
    q = p0[ids, y]
    lo = q.copy()
    hi = np.full_like(q, np.nextafter(1.0, 0.0))
    t = np.minimum(hi, q + (1.0 - q) * (lam / (1.0 + lam)))
    for _ in range(48):
        grad = np.log(t / q) - np.log((1.0 - t) / (1.0 - q)) - lam / (t + epsilon)
        lo = np.where(grad < 0, t, lo)
        hi = np.where(grad >= 0, t, hi)
        derivative = 1.0 / t + 1.0 / (1.0 - t) + lam / np.square(t + epsilon)
        step = t - grad / derivative
        t = np.where((step > lo) & (step < hi), step, (lo + hi) * 0.5)
    p[ids] = p0[ids] * ((1.0 - t) / (1.0 - q))[:, None]
    p[ids, y] = t
    return p


def _assigned_ids(state, candidates):
    k = candidates.shape[1]
    return np.where(state < k, candidates[np.arange(len(state)), np.minimum(state, k - 1)], -1)


def _matched_labels(state, candidates, memory):
    ids = _assigned_ids(state, candidates)
    return np.where(ids >= 0, memory["label"][np.maximum(ids, 0)], -1)


def _initial_matching(candidates, distance, a, cfg, memory_size):
    n, k = candidates.shape
    state = np.full(n, k, dtype=np.int64)
    usage = np.zeros(memory_size, dtype=np.int64)
    improvement = a[:, None] * (distance - cfg["kappa"])
    for pos in np.argsort(improvement, axis=None, kind="stable"):
        r, slot = divmod(int(pos), k)
        if improvement[r, slot] >= 0:
            break
        j = candidates[r, slot]
        if state[r] == k and usage[j] < cfg["support_capacity"]:
            state[r] = slot
            usage[j] += 1
    return state


def _energy(p, state, p0, candidates, distance, a, pair, weight, rho, memory, cfg, gamma):
    k = candidates.shape[1]
    matched = state < k
    rows = np.flatnonzero(matched)
    kl = float(np.sum(a[:, None] * p * np.log(p / p0)))
    if len(rows):
        y = memory["label"][candidates[rows, state[rows]]]
        label = float(-cfg["lambda"] * np.dot(a[rows], np.log(p[rows, y] + cfg["epsilon"])))
        feature = float(np.dot(a[rows], distance[rows, state[rows]]))
    else:
        label = feature = 0.0
    null = float(cfg["kappa"] * a[~matched].sum())
    z = max(float(weight.sum()), cfg["epsilon"])
    relation = float(np.dot(weight, rho[np.arange(len(pair)), state[pair[:, 0]], state[pair[:, 1]]]) / z)
    total = kl + label + feature + null + gamma * relation
    return {"total": float(total), "kl": kl, "label": label, "feature": feature,
            "null": null, "relation": relation, "weighted_relation": float(gamma * relation)}


def _x_sweep(p, state, candidates, distance, a, pair, weight, rho, memory, cfg, gamma, reverse):
    """Feasible single-coordinate descent; every move lowers the same E."""
    n, k = candidates.shape
    state = state.copy()
    ids = _assigned_ids(state, candidates)
    usage = np.bincount(ids[ids >= 0], minlength=len(memory["feat"]))
    unary = a[:, None] * (distance - cfg["lambda"] * np.log(
        p[np.arange(n)[:, None], memory["label"][candidates]] + cfg["epsilon"]))
    adjacency = [[] for _ in range(n)]
    scale = gamma / max(float(weight.sum()), cfg["epsilon"])
    if gamma:
        for e, (r, s) in enumerate(pair):
            adjacency[r].append((e, int(s), True))
            adjacency[s].append((e, int(r), False))
    moves = 0
    for r in (range(n - 1, -1, -1) if reverse else range(n)):
        old = state[r]
        if old < k:
            usage[candidates[r, old]] -= 1
        costs = np.r_[unary[r], a[r] * cfg["kappa"]]
        for e, s, forward in adjacency[r]:
            costs += scale * weight[e] * (rho[e, :, state[s]] if forward else rho[e, state[s], :])
        costs[:k][usage[candidates[r]] >= cfg["support_capacity"]] = np.inf
        best = int(np.argmin(costs))
        if costs[best] < costs[old] - 1e-12:
            state[r] = best
            moves += 1
        if state[r] < k:
            usage[candidates[r, state[r]]] += 1
    return state, moves


def _solve(p0, candidates, distance, a, pair, weight, rho, memory, cfg, arm):
    gamma = 0.0 if arm == "no_structure" else cfg["gamma"]
    initial = _initial_matching(candidates, distance, a, cfg, len(memory["feat"]))
    state = initial.copy()
    fixed = arm == "fixed"
    p = p0.copy() if fixed else optimal_probabilities(
        p0, _matched_labels(state, candidates, memory), cfg["lambda"], cfg["epsilon"])
    energy = _energy(p, state, p0, candidates, distance, a, pair, weight, rho, memory, cfg, gamma)
    initial_energy = dict(energy)
    history = [energy["total"]]
    fixed_states = [initial.copy()] if fixed else None
    moves = 0
    rejected_blocks = 0
    for round_id in range(cfg["max_rounds"]):
        trial = state.copy()
        for sweep in range(cfg["x_sweeps"]):
            trial, changed = _x_sweep(p, trial, candidates, distance, a, pair, weight,
                                      rho, memory, cfg, gamma, bool((round_id + sweep) % 2))
            moves += changed
        trial_p = p0 if fixed else optimal_probabilities(
            p0, _matched_labels(trial, candidates, memory), cfg["lambda"], cfg["epsilon"])
        score = _energy(trial_p, trial, p0, candidates, distance, a, pair, weight, rho, memory, cfg, gamma)
        if score["total"] <= energy["total"]:
            state, p, energy = trial, trial_p.copy(), score
        else:
            rejected_blocks += 1
        history.append(energy["total"])
        if fixed:
            # Every proposed endpoint is capacity-feasible, even if numerical
            # scoring rejected it for continuing the fixed-P0 search.
            fixed_states.append(trial.copy())
    fixed_p_history = list(history) if fixed else None
    if fixed:
        # X search has finished using P=p0 exclusively. Profile every feasible
        # round endpoint, including the initial X, without feedback to search.
        # P solves = max_rounds + 1, the same count as the joint arm.
        profiled_energies = []
        selected_profile = 0
        history = []
        for index, candidate_state in enumerate(fixed_states):
            candidate_p = optimal_probabilities(
                p0, _matched_labels(candidate_state, candidates, memory),
                cfg["lambda"], cfg["epsilon"])
            profile = _energy(candidate_p, candidate_state, p0, candidates, distance,
                              a, pair, weight, rho, memory, cfg, gamma)
            profiled_energies.append(profile)
            if index == 0:
                initial_energy = dict(profile)
            if index == 0 or profile["total"] < energy["total"]:
                state, p, energy = candidate_state.copy(), candidate_p, profile
                selected_profile = index
            history.append(energy["total"])
    null_state = np.full(len(state), candidates.shape[1], dtype=np.int64)
    null_energy = _energy(p0, null_state, p0, candidates, distance, a, pair, weight, rho, memory, cfg, gamma)
    before_null = dict(energy)
    if null_energy["total"] <= energy["total"]:
        state, p, energy = null_state, p0.copy(), null_energy
    history.append(energy["total"])
    ids = _assigned_ids(state, candidates)
    use = np.bincount(ids[ids >= 0], minlength=len(memory["feat"]))
    active_edge = (state[pair[:, 0]] < candidates.shape[1]) & (state[pair[:, 1]] < candidates.shape[1])
    z = max(float(weight.sum()), cfg["epsilon"])
    split = np.zeros(len(pair), dtype=bool)
    if active_edge.any():
        e = pair[active_edge]
        split[active_edge] = memory["patch"][ids[e[:, 0]]] != memory["patch"][ids[e[:, 1]]]
    detail = {
        "initial_energy": initial_energy, "final_energy": energy,
        "all_null_energy": null_energy, "pre_null_energy": before_null,
        "history": history, "fixed_p_history": fixed_p_history,
        "x_sweeps": cfg["max_rounds"] * cfg["x_sweeps"], "x_moves": moves,
        "rejected_blocks": rejected_blocks,
        "capacity": min(cfg["support_capacity"], len(state)),
        "max_support_usage": int(use.max(initial=0)),
        "capacity_violations": int(np.count_nonzero(use > cfg["support_capacity"])),
        "effective_relation_coverage": float(weight[active_edge].sum() / z),
        "cross_patch_coverage": float(weight[split].sum() / z),
        "active_edges": int(active_edge.sum()), "edges": len(pair),
        "unique_matched_patches": int(len(np.unique(memory["patch"][ids[ids >= 0]]))),
    }
    if fixed:
        detail.update({"P_fixed_during_X": True,
                       "profiled_energies": profiled_energies,
                       "selected_profile": None if energy is null_energy else selected_profile,
                       "history_rule": "best-so-far profiled full energy, followed by all-null comparison"})
        if cfg["debug"]:
            detail["profiled_assignments"] = [_assigned_ids(s, candidates).tolist() for s in fixed_states]
    if cfg["debug"]:
        detail.update({"assignment": ids.tolist(), "initial_assignment": _assigned_ids(initial, candidates).tolist(),
                       "p0": p0.tolist(), "P": p.tolist(), "region_weights": a.tolist()})
    return p, ids >= 0, detail


def _knn(p0, candidates, distance, memory, cfg):
    p = p0.copy()
    active = np.zeros(len(p0), dtype=bool)
    for r in range(len(p0)):
        ids = candidates[r, :cfg["knn_k"]]
        ids = ids[distance[r, :cfg["knn_k"]] < cfg["kappa"]]
        if len(ids):
            vote = np.bincount(memory["label"][ids], minlength=p.shape[1]) / len(ids)
            p[r] = (1.0 - cfg["knn_alpha"]) * p0[r] + cfg["knn_alpha"] * vote
            active[r] = True
    return p, active


def _graph(p0, candidates, distance, a, pair, weight, memory, cfg):
    state = _initial_matching(candidates, distance, a, cfg, len(memory["feat"]))
    matched = state < candidates.shape[1]
    if not matched.any():
        return p0.copy(), matched
    n = len(p0)
    diagonal = a * (1.0 + cfg["graph_support"] * matched)
    matrix = np.diag(diagonal)
    rhs = a[:, None] * p0
    rows = np.flatnonzero(matched)
    labels = memory["label"][candidates[rows, state[rows]]]
    rhs[rows, labels] += a[rows] * cfg["graph_support"]
    for (r, s), w in zip(pair, weight / max(float(weight.sum()), cfg["epsilon"])):
        v = cfg["graph_strength"] * w
        matrix[r, r] += v
        matrix[s, s] += v
        matrix[r, s] -= v
        matrix[s, r] -= v
    p = np.linalg.solve(matrix, rhs)
    p = np.maximum(p, np.finfo(np.float64).tiny)
    p /= p.sum(axis=1, keepdims=True)
    active = matched | np.any(np.abs(p - p0) > 1e-12, axis=1)
    p[~active] = p0[~active]
    return p, active


def _decode(prob, baseline, inverse, p0, p, active, epsilon, batch_size):
    pred = baseline.copy()
    # Identity bypass is exact: never touch an all-null point with arithmetic.
    ids = np.flatnonzero(active[inverse])
    ratio = np.ones_like(p0)
    ratio[active] = (p[active] + epsilon) / (p0[active] + epsilon)
    for start in range(0, len(ids), batch_size):
        point_ids = ids[start:start + batch_size]
        score = prob[point_ids] * ratio[inverse[point_ids]]
        # Argmax is identical before/after all-C normalization.
        pred[point_ids] = score.argmax(axis=1)
    return pred


def _energy_summary(details):
    return {
        "windows": len(details),
        "initial_sum": float(sum(d["initial_energy"]["total"] for d in details)),
        "final_sum": float(sum(d["final_energy"]["total"] for d in details)),
        "all_null_sum": float(sum(d["all_null_energy"]["total"] for d in details)),
        "relation_sum": float(sum(d["final_energy"]["relation"] for d in details)),
        "weighted_relation_sum": float(sum(d["final_energy"]["weighted_relation"] for d in details)),
        "max_step_increase": float(max([0.0] + [max(np.diff(d["history"])) for d in details])),
        "max_final_minus_initial": float(max([0.0] + [d["final_energy"]["total"] - d["initial_energy"]["total"] for d in details])),
        "max_final_minus_null": float(max([0.0] + [d["final_energy"]["total"] - d["all_null_energy"]["total"] for d in details])),
    }


def infer_variants(coord: np.ndarray, feature: np.ndarray, prob: np.ndarray,
                   memory: Dict[str, np.ndarray], settings: dict,
                   device: str = "cpu") -> dict:
    """Return predictions[int64 N], accept_masks[bool N], JSON-safe diagnostics/timings/checks.

    `settings['arms']` selects a subset of ARMS. Returned timings are independent
    arm totals including the shared validation, aggregation, memory preparation
    and retrieval. Do not sum them as the actual multi-arm execution time; use
    checks['wall_seconds']. All raw query/support arrays are read-only inputs.
    Memory label is the authorized support label, not a query GT field. The
    caller owns class mapping, support authorization and scene-level protocol.
    """
    begin = time.perf_counter()
    cfg = _settings(settings)
    _validate(coord, feature, prob, memory)
    device = str(device)
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError("device must be cpu or cuda[:index]")
    baseline = prob.argmax(axis=1).astype(np.int64, copy=False)
    base_seconds = time.perf_counter() - begin
    predictions, diagnostics, timings = {}, {}, {}
    accept_masks = {}
    metadata = {
        "effective_settings": cfg,
        "solver": "capacity-feasible hard X; conditional exact full-C P; local coordinate descent",
        "energy": "KL(P||p0)+lambda*label_NLL+feature+kappa*null+gamma*R_rel",
        "initialization": "capacity-feasible feature-greedy X; exact P except B4 uses p0",
        "region_rule": "floor(coord/region_size), split by physical window, uniform point means",
        "window_rule": "origin-anchored half-open unique windows; lexicographic groups <=64",
        "window_overlap": False,
        "boundary_rule": "omit inter-window/group edges; Z is sum of ALL within-group edge weights",
        "null_rule": "zero residual and exact raw-prob argmax for each null region; no overlap",
        "region_weights": "point count / total point count in the local group",
        "patch_identity": "(scene, patch); different patches cost exactly 1",
        "patch_split_cost": 1.0,
        "capacity_rule": "min(support_capacity, local region count), integral per support node",
        "point_decoder": "all-C probability ratio; argmax before equivalent normalization",
        "probability_preprocessing": "row normalize for aggregation; clip region p0 to epsilon and renormalize",
        "feature_preprocessing": "normalize private point copies, mean per region, normalize region mean",
        "shuffle_rule": "seeded within-(scene,patch) support-coordinate permutation; labels/features/candidates fixed",
        "backend": "numpy_cpu" if device == "cpu" else "torch_cuda_retrieval_numpy_cpu_solver",
        "device": device, "num_points": len(coord), "num_classes": prob.shape[1],
        "memory_input_nodes": len(memory["feat"]), "query_gt_used": False,
        "model_parameters_modified": False,
        "baseline_exact": True,
    }
    if "baseline" in cfg["arms"]:
        predictions["baseline"] = baseline.copy()
        accept_masks["baseline"] = np.zeros(len(coord), dtype=bool)
        diagnostics["baseline"] = {"accept_points": 0, "null_points": len(coord), "changed_points": 0,
                                   "method": "exact input prob.argmax"}
        timings["baseline"] = base_seconds
    others = [arm for arm in cfg["arms"] if arm != "baseline"]
    if not others or not len(coord) or not len(memory["feat"]):
        for arm in others:
            predictions[arm] = baseline.copy()
            accept_masks[arm] = np.zeros(len(coord), dtype=bool)
            diagnostics[arm] = {"accept_points": 0, "null_points": len(coord), "changed_points": 0,
                                "reason": "empty query or memory", "all_null_identity": True}
            timings[arm] = time.perf_counter() - begin
        metadata.update({"num_regions": 0, "num_windows": 0, "memory_nodes": 0,
                         "wall_seconds": time.perf_counter() - begin})
        return {"predictions": predictions, "accept_masks": accept_masks,
                "diagnostics": diagnostics, "timings": timings, "checks": metadata}
    t = time.perf_counter()
    mem = _prepare_memory(memory, cfg)
    memory_seconds = time.perf_counter() - t
    t = time.perf_counter()
    regions = _aggregate(coord, feature, prob, cfg)
    aggregation_seconds = time.perf_counter() - t
    t = time.perf_counter()
    candidates, distance = _retrieve(regions["feat"], regions["p0"], mem, cfg, device)
    retrieval_seconds = time.perf_counter() - t
    shared_seconds = time.perf_counter() - begin
    metadata.update({
        "num_regions": len(regions["p0"]), "num_windows": len(regions["groups"]),
        "physical_windows": regions["physical_windows"], "split_windows": regions["split_windows"],
        "memory_nodes": len(mem["feat"]), "memory_patch_count": int(len(np.unique(mem["patch"]))),
        "memory_norm_copy": True,
        "shuffle_changed_nodes": int(np.count_nonzero(np.any(mem["coord"] != mem["shuffled_coord"], axis=1))),
        "candidate_hash": hashlib.sha256(candidates.tobytes()).hexdigest(),
        "top1_class_available": int(np.isin(regions["p0"].argmax(axis=1), mem["label"]).sum()),
        "top1_class_in_candidates": int(np.any(mem["label"][candidates] == regions["p0"].argmax(axis=1)[:, None], axis=1).sum()),
        "preprocessing_seconds": {"validation": base_seconds, "memory": memory_seconds,
                                  "aggregation": aggregation_seconds, "retrieval": retrieval_seconds},
        "shared_seconds": shared_seconds,
    })
    # Geometry tensors are bounded by one local group, not all scene pairs.
    output_p = {arm: regions["p0"].copy() for arm in others}
    active = {arm: np.zeros(len(regions["p0"]), dtype=bool) for arm in others}
    details = {arm: [] for arm in others}
    solve_seconds = {arm: 0.0 for arm in others}
    geometry_seconds = 0.0
    for ids in regions["groups"]:
        p0 = regions["p0"][ids]
        cand, dist = candidates[ids], distance[ids]
        a = regions["counts"][ids].astype(np.float64)
        a /= a.sum()
        t = time.perf_counter()
        pair, length, weight = _edges(regions["coord"][ids], cfg)
        rho = _relation_tensor(pair, length, cand, mem, cfg)
        geometry_seconds += time.perf_counter() - t
        for arm in others:
            t = time.perf_counter()
            if arm == "knn":
                local_p, local_active = _knn(p0, cand, dist, mem, cfg)
            elif arm == "graph":
                local_p, local_active = _graph(p0, cand, dist, a, pair, weight, mem, cfg)
            else:
                this_rho = _relation_tensor(pair, length, cand, mem, cfg, True) if arm == "shuffled" else rho
                local_p, local_active, detail = _solve(p0, cand, dist, a, pair, weight,
                                                       this_rho, mem, cfg, arm)
                if cfg["debug"]:
                    detail["region_ids"] = ids.tolist()
                details[arm].append(detail)
            output_p[arm][ids] = local_p
            active[arm][ids] = local_active
            solve_seconds[arm] += time.perf_counter() - t
    for arm in others:
        t = time.perf_counter()
        predictions[arm] = _decode(prob, baseline, regions["inverse"], regions["p0"],
                                   output_p[arm], active[arm], cfg["epsilon"], cfg["aggregation_batch_size"])
        decode_seconds = time.perf_counter() - t
        accept_masks[arm] = active[arm][regions["inverse"]].copy()
        accepted = int(regions["counts"][active[arm]].sum())
        diag = {
            "accept_points": accepted, "null_points": len(coord) - accepted,
            "accept_regions": int(active[arm].sum()), "null_regions": int((~active[arm]).sum()),
            "changed_points": int(np.count_nonzero(predictions[arm] != baseline)),
            "all_null_identity": bool(accepted != 0 or np.array_equal(predictions[arm], baseline)),
            "candidate_hash": metadata["candidate_hash"],
            "effective_lambda": cfg["lambda"] if arm not in ("knn", "graph") else None,
            "effective_gamma": 0.0 if arm == "no_structure" else (cfg["gamma"] if arm not in ("knn", "graph") else None),
            "timing_seconds": {"shared": shared_seconds, "geometry": geometry_seconds,
                               "solve": solve_seconds[arm], "decode": decode_seconds},
        }
        if details[arm]:
            ds = details[arm]
            diag.update({
                "energy": _energy_summary(ds),
                "x_sweeps_per_window": cfg["max_rounds"] * cfg["x_sweeps"],
                "x_moves": sum(d["x_moves"] for d in ds),
                "capacity_violations": sum(d["capacity_violations"] for d in ds),
                "max_support_usage": max(d["max_support_usage"] for d in ds),
                "effective_relation_coverage_mean": float(np.mean([d["effective_relation_coverage"] for d in ds])),
                "cross_patch_coverage_mean": float(np.mean([d["cross_patch_coverage"] for d in ds])),
                "active_edges": sum(d["active_edges"] for d in ds),
                "edges": sum(d["edges"] for d in ds),
                "P_fixed_during_X": arm == "fixed",
            })
            if cfg["debug"]:
                diag["windows"] = ds
        else:
            diag["method"] = ("uniform nearest-k label vote, fixed convex probability fusion; no capacity"
                              if arm == "knn" else "feature-fixed capacity matching; anchored quadratic graph probability solve")
        diagnostics[arm] = diag
        timings[arm] = shared_seconds + geometry_seconds + solve_seconds[arm] + decode_seconds
    metadata["geometry_seconds"] = geometry_seconds
    metadata["wall_seconds"] = time.perf_counter() - begin
    metadata["all_capacity_checks_pass"] = all(d.get("capacity_violations", 0) == 0 for d in diagnostics.values())
    metadata["all_energy_checks_pass"] = all(d.get("energy", {}).get("max_step_increase", 0.0) <= 1e-10 for d in diagnostics.values())
    if cfg["debug"]:
        metadata.update({"region_inverse": regions["inverse"].tolist(), "region_keys": regions["keys"].tolist(),
                         "candidates": candidates.tolist(), "candidate_distances": distance.tolist(),
                         "memory_source_index": mem["source_index"].tolist()})
    return {"predictions": predictions, "accept_masks": accept_masks,
            "diagnostics": diagnostics, "timings": timings, "checks": metadata}
