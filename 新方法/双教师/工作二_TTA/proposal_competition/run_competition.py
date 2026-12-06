#!/usr/bin/env python3
"""Fixed N2-3D CPU probe. No torch, model forward, query fitting, or grid.
--input-dir PREPARED --dev-dir DEV --out-dir OUT --wall-seconds 1200
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np

DEV_SHA = "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
SCENES = ("scene0392_00", "scene0181_01", "scene0276_00", "scene0445_01", "scene0336_01", "scene0656_01", "scene0617_00")
FIELDS = {"point_id", "coord", "prob", "masks", "confidence", "dc_feat"}
BRANCHES = ("source", "partition_majority", "partition_probpool", "confidence_nms", "same_cost_greedy", "main_exchange", "dc_shuffle")
CONTROLS, MAIN, SHUFFLE = (1, 2, 3, 4), 5, 6
PROVENANCE = "legacy_cache_provenance_partial"
SAMPLE_SIZE, MAX_CANDIDATES, MAX_EXCHANGES, SCENE_SECONDS, EPS = 32768, 256, 20, 150., 1e-12
PARAMETERS = dict(seed=20261106, sample_size=SAMPLE_SIZE, candidate_cap=MAX_CANDIDATES, max_exchanges=MAX_EXCHANGES,
                  improvement_epsilon=EPS, conflict="any_shared_sample_point", utility="(n/M)*(rho*g*max(q)-delta-b)-1/M",
                  coefficients=[1, 1, 1, 1], seed_rule="first 8 bytes big-endian SHA256 of 20261106|scene|purpose",
                  sample_purpose="sample", shuffle_purpose="dc_shuffle", cap_rule="floor linspace(0,K-1,256), before dedup",
                  optimization="one positive-U greedy then at most 20 best 1/2 exchanges; local, not global optimality")


def require(ok, message):
    if not ok:
        raise ValueError(message)


class BudgetExceeded(RuntimeError):
    pass


def checkpoint(deadline, clock=time.monotonic):
    if clock() >= deadline:
        raise BudgetExceeded("single-scene 150-second budget exhausted; whole probe incomplete")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, exclusive=False):
    path = Path(path)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as f:
            f.write(text)
    else:
        temp = path.with_suffix(".tmp")
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, path)
    return sha(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        require(len(f.files) == len(set(f.files)), "duplicate NPZ field")
        return {key: f[key] for key in f.files}


def save_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return sha(path)


def child(root, relative):
    root = Path(root).resolve(); path = (root / relative).resolve()
    require(root in path.parents, "input path escapes root")
    return path


def seed(scene, purpose):
    return int.from_bytes(hashlib.sha256(f"20261106|{scene}|{purpose}".encode()).digest()[:8], "big")


def select_candidates(masks, sample):
    k = len(masks)
    capped = np.linspace(0, k - 1, MAX_CANDIDATES, dtype=np.int64) if k > MAX_CANDIDATES else np.arange(k)
    cap_set, seen, retained, selected, records = set(capped.tolist()), {}, [], [], []
    for original_id in range(k):
        rec = dict(original_id=original_id)
        if original_id not in cap_set:
            rec["status"] = "cap_not_selected"
        else:
            mask = np.asarray(masks[original_id, sample], dtype=bool)
            count = int(mask.sum()); rec["sample_points"] = count
            key = np.packbits(mask).tobytes()
            if count == 0:
                rec["status"] = "empty_on_sample"
            elif key in seen:
                rec.update(status="duplicate_on_sample", kept_original_id=seen[key])
            else:
                seen[key] = original_id; retained.append(original_id); selected.append(mask)
                rec["status"] = "retained"
        records.append(rec)
    return np.asarray(retained, dtype=np.int64), np.asarray(selected, dtype=bool).reshape(len(retained), len(sample)), records


def conflict_graph(masks):
    packed = np.packbits(masks, axis=1)
    k = len(masks); graph = np.zeros((k, k), dtype=bool)
    for i in range(k):
        graph[i, i+1:] = np.any(packed[i+1:] & packed[i], axis=1)
    return graph | graph.T


def utilities(masks, confidence, prob, dc):
    """All arithmetic uses float64; no probabilities or confidence are calibrated."""
    p, f = np.asarray(prob, dtype=np.float64), np.asarray(dc, dtype=np.float64)
    m, c = p.shape; k, d = len(masks), f.shape[1]
    norm = np.linalg.norm(f, axis=1, keepdims=True)
    f = np.divide(f, norm, out=np.zeros_like(f), where=norm > 0)
    sorted_conf = np.sort(confidence)
    rho = (np.searchsorted(sorted_conf, confidence, "left") + np.searchsorted(sorted_conf, confidence, "right")) / (2. * k) if k else np.empty(0)
    q, mu, mu_class = np.zeros((k, c)), np.zeros((k, d)), np.zeros((k, c, d))
    n = masks.sum(1).astype(np.int64)
    labels, delta, g, b = np.zeros(k, dtype=np.int64), np.zeros(k), np.zeros(k), np.zeros(k)
    for i, mask in enumerate(masks):
        require(n[i] > 0, "empty retained proposal")
        pi, fi = p[mask], f[mask]
        q[i] = pi.mean(0); labels[i] = q[i].argmax()
        delta[i] = np.mean(pi.max(1) - pi[:, labels[i]])
        mu[i] = fi.mean(0); g[i] = np.dot(mu[i], mu[i])
        mass = pi.sum(0)
        mu_class[i] = np.divide(pi.T @ fi, mass[:, None], out=np.zeros((c, d)), where=mass[:, None] > 0)
        b[i] = np.sum(q[i] * np.sum((mu_class[i] - mu[i]) ** 2, axis=1))
    reward = rho * g * q.max(1) if k else np.empty(0)
    u = (n / m) * (reward - delta - b) - 1. / m
    require(np.isfinite(u).all(), "nonfinite utility")
    return dict(n=n, q=q, label=labels, mu=mu, class_mu=mu_class, rho=rho, g=g, delta=delta, b=b,
                confidence=np.asarray(confidence), reward=reward, penalty=np.full(k, 1. / m), U=u)


def feasible(chosen, graph):
    return not bool(graph[np.ix_(chosen, chosen)].any())


def greedy(values, graph, ids, positive_only=False):
    order = sorted(range(len(ids)), key=lambda i: (-float(values[i]), int(ids[i])))
    chosen = []
    for i in order:
        if positive_only and values[i] <= EPS:
            continue
        if not graph[i, chosen].any():
            chosen.append(i)
    return sorted(chosen, key=lambda i: int(ids[i]))


def exchange(u, graph, ids, initial, check=lambda: None):
    """Enumerate singles and disjoint pairs; deterministic best improving exchange."""
    require(feasible(initial, graph), "initial set infeasible")
    selected = set(initial); history = []
    bits = [sum(1 << int(j) for j in np.flatnonzero(row)) for row in graph]
    values = [float(v) for v in u]
    for iteration in range(MAX_EXCHANGES):
        check()
        chosen_bits = sum(1 << i for i in selected)
        available = sorted(set(range(len(ids))) - selected, key=lambda i: int(ids[i]))
        cache = {0: 0.}
        def removed_value(mask):
            if mask not in cache:
                t, total = mask, 0.
                while t:
                    low = t & -t; total += values[low.bit_length() - 1]; t -= low
                cache[mask] = total
            return cache[mask]
        best = None
        def consider(new):
            nonlocal best
            remove_bits = 0
            for i in new:
                remove_bits |= bits[i]
            remove_bits &= chosen_bits
            gain = sum(values[i] for i in new) - removed_value(remove_bits)
            tie = tuple(int(ids[i]) for i in new)
            if gain > EPS and (best is None or gain > best[0] or (gain == best[0] and tie < best[1])):
                best = (gain, tie, new, remove_bits)
        for a, i in enumerate(available):
            check(); consider((i,))
            for j in available[a+1:]:
                if not graph[i, j]:
                    consider((i, j))
        if best is None:
            break
        gain, _, new, removed_bits = best
        removed = sorted(i for i in selected if removed_bits & (1 << i))
        before = sum(values[i] for i in sorted(selected))
        selected.difference_update(removed); selected.update(new)
        after = sum(values[i] for i in sorted(selected))
        require(feasible(sorted(selected), graph) and after > before, "non-improving/infeasible exchange")
        history.append(dict(iteration=iteration, added_ids=[int(ids[i]) for i in new], removed_ids=[int(ids[i]) for i in removed],
                            selected_ids=[int(ids[i]) for i in sorted(selected)], objective_before=before, objective_after=after,
                            net_gain=gain, actual_objective_gain=after-before))
    return sorted(selected, key=lambda i: int(ids[i])), history


def competitive_structure(graph, ids):
    for i in range(len(ids)):
        neighbors = np.flatnonzero(graph[i])
        for a, j in enumerate(neighbors):
            for k in neighbors[a+1:]:
                if not graph[j, k]:
                    return [int(ids[i]), int(ids[j]), int(ids[k])]
    return None


def validate_arrays(data, n, expected_proposals=None):
    require(set(data) == FIELDS, "prepared six-field whitelist mismatch")
    require(n > 0 and data["point_id"].dtype.kind in "iu" and np.array_equal(data["point_id"], np.arange(n)), "raw point identity mismatch")
    for name, width in (("coord", 3), ("prob", 57), ("dc_feat", 32)):
        require(data[name].shape == (n, width) and data[name].dtype.kind == "f" and np.isfinite(data[name]).all(), "invalid " + name)
    p = data["prob"]
    require(np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1), 1, rtol=0, atol=1e-5), "invalid probability simplex")
    masks, conf = data["masks"], data["confidence"]
    require(masks.ndim == 2 and masks.dtype.kind == "b" and masks.shape[1] == n, "invalid proposal masks")
    require(conf.shape == (len(masks),) and conf.dtype.kind == "f" and np.isfinite(conf).all() and np.all((conf >= 0) & (conf <= 1)), "invalid confidence")
    require(expected_proposals is None or len(masks) == expected_proposals, "prepared proposal count mismatch")


def process_scene(scene, data, check=lambda: None):
    n = len(data["point_id"]); validate_arrays(data, n)
    check()
    sample = np.sort(np.random.default_rng(seed(scene, "sample")).choice(n, min(n, SAMPLE_SIZE), replace=False))
    ids, masks, filtering = select_candidates(data["masks"], sample)
    confidence = data["confidence"][ids]
    p, dc = data["prob"][sample], data["dc_feat"][sample]
    base = data["prob"].argmax(1).astype(np.int16)
    graph = conflict_graph(masks); check()
    terms = utilities(masks, confidence, p, dc); check()
    permutation = np.random.default_rng(seed(scene, "dc_shuffle")).permutation(len(sample))
    shuffled = utilities(masks, confidence, p, dc[permutation]); check()
    init = greedy(terms["U"], graph, ids, True)
    main, main_history = exchange(terms["U"], graph, ids, init, check)
    shuffle_init = greedy(shuffled["U"], graph, ids, True)
    shuffle_set, shuffle_history = exchange(shuffled["U"], graph, ids, shuffle_init, check)
    conf_set = greedy(confidence, graph, ids)
    owner = np.full(len(sample), -1, dtype=np.int64)
    for i in sorted(range(len(ids)), key=lambda j: (-float(confidence[j]), int(ids[j]))):
        owner[masks[i] & (owner < 0)] = i
    partition = sorted(np.unique(owner[owner >= 0]).tolist())
    predictions = np.repeat(base[None, :], len(BRANCHES), axis=0)
    for i in partition:
        points = sample[owner == i]
        predictions[1, points] = np.bincount(base[points], minlength=57).argmax()
        predictions[2, points] = data["prob"][points].mean(0).argmax()
    selected_sets = [[], partition, partition, conf_set, init, main, shuffle_set]
    histories = [[], [], [], [], [], main_history, shuffle_history]
    branches = []
    for branch, chosen in enumerate(selected_sets):
        u = shuffled["U"] if branch == SHUFFLE else terms["U"]
        if branch >= 3:
            require(feasible(chosen, graph), "selected original proposals conflict")
            for i in chosen:
                predictions[branch, sample[masks[i]]] = terms["label"][i]
        branches.append(dict(name=BRANCHES[branch], selected_ids=ids[chosen].tolist(),
                             set_semantics="clipped_ownership_partitions" if branch in (1, 2) else "original_proposals",
                             output_regions_disjoint=True, original_proposals_disjoint=feasible(chosen, graph),
                             objective_original_U=float(u[chosen].sum()),
                             objective_interpretation="diagnostic original-U sum; not optimized and clipped partitions differ" if branch in (1, 2) else "sum of branch U on selected original proposals",
                             exchanges=histories[branch], changed_from_source=int(np.count_nonzero(predictions[branch] != base))))
    outside = np.ones(n, dtype=bool); outside[sample] = False
    require(np.all(predictions[:, outside] == base[outside]), "prediction escaped common sample domain")
    witness = competitive_structure(graph, ids)
    action_ids = [int(ids[i]) for i in range(len(ids)) if terms["U"][i] > EPS and np.any(base[sample[masks[i]]] != terms["label"][i])]
    triggers = dict(competition_structure=witness is not None, positive_U_changes_source=bool(action_ids),
                    exchange_changes_set_and_prediction=main != init and bool(np.any(predictions[MAIN] != predictions[4])))
    metadata = dict(scene=scene, n_points=n, sample_points=len(sample), sample_fraction=len(sample)/n,
                    input_candidates=len(data["masks"]), retained_candidates=len(ids), filtering=filtering,
                    sample_seed=seed(scene, "sample"), shuffle_seed=seed(scene, "dc_shuffle"), branches=branches,
                    GT_free_triggers=triggers, competition_structure_witness=witness, positive_U_action_ids=action_ids,
                    positive_U_count=int((terms["U"] > EPS).sum()), all_nonpositive=not bool((terms["U"] > EPS).any()),
                    greedy_initial_ids=ids[init].tolist(), shuffle_initial_ids=ids[shuffle_init].tolist(),
                    main_score_gain=float(terms["U"][main].sum()-terms["U"][init].sum()),
                    shuffle_score_gain=float(shuffled["U"][shuffle_set].sum()-shuffled["U"][shuffle_init].sum()),
                    method="deterministic local greedy/exchange, no global-optimum claim")
    arrays = dict(point_id=data["point_id"], sample_point_id=sample, predictions=predictions, candidate_ids=ids,
                  candidate_masks=masks, conflict=graph, partition_owner_index=owner,
                  partition_owner_original_id=np.where(owner >= 0, ids[np.maximum(owner, 0)] if len(ids) else -1, -1),
                  dc_shuffle_permutation=permutation)
    arrays.update({"main_"+k: v for k, v in terms.items()})
    arrays.update({"shuffle_"+k: v for k, v in shuffled.items()})
    check()
    return arrays, metadata


def count_results(target, predictions, reference):
    require(target.ndim == 1 and target.dtype.kind in "iu" and np.all((target >= -1) & (target < 12)), "unauthorized target")
    require(predictions.shape == (7, len(target)) and predictions.dtype.kind in "iu" and np.all((predictions >= 0) & (predictions < 57)), "prediction shape/class range")
    valid = target >= 0; y = target[valid].astype(np.int64); p = predictions[:, valid]; ref = p[reference]
    cms = np.zeros((7, 57, 57), dtype=np.int64); changes = np.zeros((7, 3, 12), dtype=np.int64)
    for i, row in enumerate(p):
        cms[i] = np.bincount(y*57 + row, minlength=57*57).reshape(57, 57)
        for j, mask in enumerate(((ref != y) & (row == y), (ref == y) & (row != y), (ref != y) & (row != y) & (row != ref))):
            changes[i, j] = np.bincount(y[mask], minlength=12)
    return cms, changes


def metrics(cm):
    hit = np.diag(cm)[:12]; target, pred = cm.sum(1), cm.sum(0)
    union = target[:12] + pred[:12] - hit
    iou = np.divide(100.*hit, union, out=np.zeros(12), where=union > 0)
    return dict(macro_iou=float(iou.mean()), class_iou=iou.tolist(), target_counts=target[:12].tolist(),
                prediction_counts=pred.tolist(), classes_present=bool(np.all(target[:12] > 0)))


def summarize(cms, pair_changes, metadata):
    pooled = cms.sum(0); met = [metrics(cm) for cm in pooled]
    best = min(CONTROLS, key=lambda i: (-met[i]["macro_iou"], i))
    comparisons = {}
    for reference in (0, best, SHUFFLE):
        changes = pair_changes[:, reference, MAIN]
        net = changes[:, 0].sum(1) - changes[:, 1].sum(1)
        comparisons[BRANCHES[reference]] = dict(reference_index=reference, delta_macro_iou=met[MAIN]["macro_iou"]-met[reference]["macro_iou"],
            corrected=int(changes[:, 0].sum()), damaged=int(changes[:, 1].sum()), wrong_to_wrong=int(changes[:, 2].sum()), net_corrected=int(net.sum()),
            class_corrected=changes[:, 0].sum(0).tolist(), class_damaged=changes[:, 1].sum(0).tolist(), class_wrong_to_wrong=changes[:, 2].sum(0).tolist(),
            positive_net_scenes=int((net > 0).sum()), per_scene={s: dict(net_corrected=int(net[j]), corrected=int(changes[j, 0].sum()),
                damaged=int(changes[j, 1].sum()), delta_macro_iou=metrics(cms[j, MAIN])["macro_iou"]-metrics(cms[j, reference])["macro_iou"]) for j, s in enumerate(SCENES)})
    triggers = {key: any(metadata[s]["GT_free_triggers"][key] for s in SCENES) for key in metadata[SCENES[0]]["GT_free_triggers"]}
    source, control, shuffle = (comparisons[BRANCHES[i]] for i in (0, best, SHUFFLE))
    gates = dict(all_12_base_present=met[0]["classes_present"], GT_free_all_three=all(triggers.values()),
                 versus_source=source["delta_macro_iou"] > 0 and source["net_corrected"] >= 0,
                 versus_best_control=control["delta_macro_iou"] > 0 and control["positive_net_scenes"] >= 5,
                 versus_shuffle=shuffle["delta_macro_iou"] > 0 and shuffle["positive_net_scenes"] >= 5)
    rows = []
    for i, name in enumerate(BRANCHES):
        changes = pair_changes[:, 0, i]
        rows.append(dict(index=i, branch=name, **met[i], cm=pooled[i].tolist(),
            corrected=changes[:, 0].sum(0).tolist(), damaged=changes[:, 1].sum(0).tolist(), wrong_to_wrong=changes[:, 2].sum(0).tolist(),
            per_scene={s: dict(**metrics(cms[j, i]), corrected=changes[j, 0].tolist(), damaged=changes[j, 1].tolist(),
                               wrong_to_wrong=changes[j, 2].tolist()) for j, s in enumerate(SCENES)}))
    return dict(decision="continue_conditional" if all(gates.values()) else "stop", gates=gates, GT_free_triggers=triggers,
                trigger_aggregation="each necessary condition occurs in at least one of seven scenes; all per-scene flags retained",
                best_control_index=best, best_control=BRANCHES[best], main_comparisons=comparisons, results=rows)


def evaluate_saved(out, dev, commits, metadata, artifacts, progress):
    seal_path = out / "prediction_seal.json"
    require(seal_path.is_file(), "all seven scenes must be sealed before GT")
    seal = read_json(seal_path)
    require(seal["predictions_before_GT"] is True and seal["artifacts"] == artifacts and seal["scenes"] == list(SCENES), "prediction seal mismatch")
    expected = {f"scenes/{s}/{name}" for s in SCENES for name in ("predictions.npz", "selection.json")}
    require(set(artifacts) == expected, "incomplete or extra pre-GT artifact set")
    for relative, expected_sha in artifacts.items():
        require(sha(child(out, relative)) == expected_sha, "sealed artifact changed: " + relative)
    cms, pairs, sample_cms, target_hashes = [], [], [], {}
    for j, scene in enumerate(SCENES):
        progress("evaluate_saved_base_GT_CPU", j, 7, scene)
        pred = load_npz(child(out, f"scenes/{scene}/predictions.npz"))
        relative = f"evaluator/targets_{scene}.npz"; target_path = child(dev, relative)
        require(set(commits[scene]["evaluator_files"]) == {relative}, "unauthorized evaluator paths")
        target_hashes[str(target_path)] = sha(target_path)
        require(target_hashes[str(target_path)] == commits[scene]["evaluator_files"][relative], "authorized target SHA mismatch")
        target = load_npz(target_path)  # Sole query-GT reader: only after the GLOBAL seal and all hashes.
        require(set(target) == {"point_id", "target"} and np.array_equal(target["point_id"], pred["point_id"]), "target/raw point identity mismatch")
        cm, _ = count_results(target["target"], pred["predictions"], 0)
        require(cm[0].sum(1)[:12].tolist() == commits[scene]["base_counts"], "authorized base class counts mismatch")
        cms.append(cm)
        pairs.append(np.asarray([count_results(target["target"], pred["predictions"], r)[1] for r in range(7)]))
        sampled = pred["sample_point_id"]
        sample_cms.append(count_results(target["target"][sampled], pred["predictions"][:, sampled], 0)[0])
    cms, pairs, sample_cms = np.asarray(cms), np.asarray(pairs), np.asarray(sample_cms)
    return summarize(cms, pairs, metadata), dict(cm=cms, pair_changes=pairs, sample_cm=sample_cms, scene=np.asarray(SCENES), branch=np.asarray(BRANCHES)), target_hashes


def execute(prepared, dev, out, progress):
    inputs, artifacts, stamps = {}, {}, {}
    def bind(path, expected=None):
        path = Path(path).resolve(); stat = path.stat(); key = str(path)
        digest = sha(path)
        require(expected is None or digest == expected, "input SHA mismatch: " + key)
        require(key not in inputs or digest == inputs[key], "input changed: " + key)
        inputs[key] = digest; stamps[key] = (stat.st_size, stat.st_mtime_ns)
        require(stamps[key] == (path.stat().st_size, path.stat().st_mtime_ns), "input changed while hashing")
        return digest
    progress("verify_prepared_and_dev_roots_CPU", 0, 7)
    manifest_path, dev_path = child(prepared, "manifest.json"), child(dev, "run.json")
    manifest_sha, dev_sha = bind(manifest_path), bind(dev_path, DEV_SHA)
    manifest, run = read_json(manifest_path), read_json(dev_path)
    require(manifest["status"] == "completed" and manifest["conditional_probe_allowed"] is True and manifest["provenance_status"] == PROVENANCE, "unapproved prepared manifest")
    require(all(manifest[k] is False for k in ("method_success", "formal_eligible", "unlock_locked_validation", "query_gt_loaded", "predictions_generated", "historical_checkpoint_identity_verified", "historical_cache_provenance_complete")), "invalid provenance/label boundary")
    require(manifest["scenes"] == list(SCENES) and set(manifest["output_sha256"]) == {f"inputs/{s}.npz" for s in SCENES}, "prepared scene whitelist")
    require(manifest["all_inputs_unchanged"] is True and manifest["input_sha256_before"] == manifest["input_sha256_after"], "prepare input stability failed")
    require(manifest["source_dev_run_sha256"] == dev_sha and manifest["source_identity_sha256"] == run["identity_sha256"] and manifest["scene_commit_sha256"] == run["scene_commit_sha256"], "prepared/dev binding mismatch")
    require(Path(manifest["source_dev_dir"]).resolve() == dev.resolve() and manifest["evaluator_files_read"] is False and set(manifest["evaluator_files_metadata"]) == set(SCENES), "prepared evaluator/path boundary")
    require(run["status"] == "completed" and run["identity"]["partition"] == "development" and run["identity"]["split"] == "train" and tuple(r["scene"] for r in run["identity"]["scenes"]) == SCENES, "only fixed train-development source")
    source_sha = {p.name: bind(p) for p in (Path(__file__).resolve(), Path(__file__).with_name("test_competition.py").resolve())}
    commits = {}
    for scene in SCENES:
        path = child(dev, f"scenes/{scene}/commit.json")
        bind(path, run["scene_commit_sha256"][scene]); commit = read_json(path)
        require(commit["status"] == "committed" and commit["scene"] == scene and commit["physical_room"] == scene[:9] and commit["identity_sha256"] == run["identity_sha256"], "dev commit identity mismatch")
        record = manifest["scene_records"][scene]
        require(record["n_points"] == commit["n_points"] and type(record["n_proposals"]) is int and 0 <= record["n_proposals"] <= 100 and record["point_id_arange"] is True and record["query_coord_equals_train_coord_bitwise"] is True, "prepared scene identity/schema mismatch")
        require(manifest["evaluator_files_metadata"][scene] == commit["evaluator_files"] and set(commit["evaluator_files"]) == {f"evaluator/targets_{scene}.npz"}, "prepared evaluator metadata binding")
        hashes = manifest["input_sha256_before"]
        require(hashes[record["input_paths"]["query"]] == commit["files"]["query.npz"] and hashes[record["input_paths"]["commit"]] == run["scene_commit_sha256"][scene], "prepared raw query binding")
        require(all(commit["checks"][k] is True for k in ("prediction_before_targets", "targets_base_only", "raw_point_alignment", "inputs_unchanged")), "dev commit checks failed")
        commits[scene] = commit
    metadata = {}
    for j, scene in enumerate(SCENES):
        started = time.monotonic(); deadline = started + SCENE_SECONDS
        check = lambda: checkpoint(deadline)
        progress("scene_competition_and_all_controls_CPU", j, 7, scene)
        relative = f"inputs/{scene}.npz"; path = child(prepared, relative)
        bind(path, manifest["output_sha256"][relative]); check()
        data = load_npz(path); validate_arrays(data, commits[scene]["n_points"], manifest["scene_records"][scene]["n_proposals"]); check()
        arrays, record = process_scene(scene, data, check)
        relative = f"scenes/{scene}/predictions.npz"
        artifacts[relative] = save_npz(out / relative, **arrays); check()
        record["elapsed_seconds"] = time.monotonic() - started
        metadata[scene] = record
        relative = f"scenes/{scene}/selection.json"
        artifacts[relative] = write_json(out / relative, record, exclusive=True); check()
        del arrays, data
    # Rehash small roots; large arrays were bound when loaded and retain stat guards.
    bind(manifest_path, manifest_sha); bind(dev_path, DEV_SHA)
    for path, stamp in stamps.items():
        stat = Path(path).stat(); require((stat.st_size, stat.st_mtime_ns) == stamp, "input changed before seal")
    seal = dict(predictions_before_GT=True, scenes=list(SCENES), branches=list(BRANCHES), artifacts=artifacts,
                input_sha256=inputs, source_sha256=source_sha, parameters=PARAMETERS, prepared_manifest_sha256=manifest_sha,
                provenance_status=PROVENANCE, formal_eligible=False, method_success=False, unlock_locked_validation=False,
                disclosures=manifest["disclosures"])
    seal_sha = write_json(out / "prediction_seal.json", seal, exclusive=True)
    result, evaluation, targets = evaluate_saved(out, dev, commits, metadata, artifacts, progress)
    inputs.update(targets)
    artifacts["evaluation.npz"] = save_npz(out / "evaluation.npz", **evaluation)
    for path, stamp in stamps.items():
        stat = Path(path).stat(); require((stat.st_size, stat.st_mtime_ns) == stamp, "input changed during evaluation")
    result.update(status="completed", completed=True, method_success=False, formal_eligible=False, unlock_locked_validation=False,
        provenance_status=PROVENANCE, disclosures=manifest["disclosures"], source_sha256=source_sha, input_sha256=inputs,
        artifact_sha256=artifacts, prediction_seal_sha256=seal_sha, parameters=PARAMETERS, scene_diagnostics=metadata,
        coverage=dict(total_original_points=sum(v["n_points"] for v in metadata.values()), total_sample_points=sum(v["sample_points"] for v in metadata.values())),
        definitions=dict(primary_metric="pooled all-original-point 12-base IoU; novel predictions retained among 57 classes; GT=-1 ignored",
            pair_changes="[scene, reference_branch, output_branch, corrected/damaged/changed_wrong_to_wrong, true_base_class]",
            sample_metrics="separate diagnostic only, never the selection metric", trigger_aggregation="each condition present in at least one scene",
            selection="fixed main only; four ordinary controls ranked by pooled macro, ties fixed branch order; no method/parameter selection",
            exposure="repeatedly exposed base training development; not novel generalization or independent validation"))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-dir", "dev-dir", "out-dir"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--wall-seconds", type=float, default=1200.)
    args = parser.parse_args(argv)
    require(np.isfinite(args.wall_seconds) and 0 < args.wall_seconds <= 1200, "wall seconds must be in (0,1200]")
    prepared, dev, out = (Path(p).resolve() for p in (args.input_dir, args.dev_dir, args.out_dir))
    require(all(out != p and out not in p.parents and p not in out.parents for p in (prepared, dev)), "OUT must be separate from inputs")
    out.mkdir(parents=True, exist_ok=True); require(not any(out.iterdir()), "OUT nonempty: refuse overwrite")
    started, lock = time.monotonic(), threading.RLock()
    state = dict(status="running", index=0, total=7, phase="start_CPU", device="cpu", threads=4, pid=os.getpid(),
                 wall_seconds=args.wall_seconds, scene_seconds=SCENE_SECONDS, provenance_status=PROVENANCE,
                 method_success=False, formal_eligible=False, unlock_locked_validation=False)
    def progress(phase, index, total, scene=None, status="running", **extra):
        with lock:
            state.update(phase=phase, index=index, total=total, scene=scene, status=status, elapsed_seconds=time.monotonic()-started, **extra)
            for name in ("run.json", "progress.json"):
                write_json(out / name, state)
            print(f"[CPU] {phase} {index}/{total} {scene or ''} {status}", flush=True)
    def terminal(status, error):
        with lock:
            progress(state["phase"], state["index"], state["total"], state.get("scene"), status, error=error, decision="incomplete", completed=False, next_task=False)
            write_json(out / "summary.json", dict(state), exclusive=True)
    def expire():
        with lock:
            if state["status"] == "running":
                terminal("budget_exhausted", "1200-second whole-probe budget exhausted")
                os._exit(2)
    timer = threading.Timer(args.wall_seconds, expire); timer.daemon = True
    progress("start_CPU", 0, 7); timer.start()
    try:
        result = execute(prepared, dev, out, progress)
        with lock:
            if time.monotonic()-started >= args.wall_seconds:
                terminal("budget_exhausted", "whole-probe wall budget exhausted"); return 2
            result.update(elapsed_seconds=time.monotonic()-started, device="cpu", threads=4, wall_seconds=args.wall_seconds)
            write_json(out / "summary.json", result, exclusive=True)
            progress("finished_CPU", 7, 7, status="completed", completed=True, decision=result["decision"])
        return 0
    except BudgetExceeded as error:
        terminal("budget_exhausted", str(error)); return 2
    except Exception as error:
        terminal("not_valid", str(error)); return 1
    finally:
        timer.cancel()


if __name__ == "__main__":
    sys.exit(main())
