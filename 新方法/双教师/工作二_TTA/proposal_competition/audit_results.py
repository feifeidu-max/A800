#!/usr/bin/env python3
"""Independent N2 saved-artifact audit; never imports/runs a producer or solver.

Only fixed seven development scenes are admitted. Geometry/utility checks run
before this auditor opens the authorized saved base targets. Proposal/conf/DC
producer caches are hash-only, never deserialized. The audit does not change
predictions, selection, parameters, core files, or any producer artifact.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

START = time.monotonic()
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))


def deadline(_sig, _frame):
    raise TimeoutError("Independent audit exceeded 175-second internal deadline")


signal.signal(signal.SIGALRM, deadline)
signal.alarm(175)
import numpy as np

ROOT = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_proposal_20261106")
RUNS = ROOT / "runs"
PREP, PROBE, CODE = RUNS / "prepared", RUNS / "probe", ROOT / "code"
DEV = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev")
SCENES = ("scene0392_00", "scene0181_01", "scene0276_00", "scene0445_01", "scene0336_01", "scene0656_01", "scene0617_00")
BRANCHES = ("source", "partition_majority", "partition_probpool", "confidence_nms", "same_cost_greedy", "main_exchange", "dc_shuffle")
PREP_SHA = "cf45b9787ab47d6bbf921d930fd4488b19e0e72d525fe84273702de61777f2fd"
DEV_SHA = "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
SUMMARY_SHA = "9fcde5b921dcfad2595b445c491e3cce62b2b87a89455c2b4537414308c093d1"
SOURCE_SHA = {
    "prepare_inputs.py": "f3965e8a80ac20541cd4c0a4c7fe101016687ee387d12ba859c0e1bf3b8b72ed",
    "test_prepare.py": "a5af1709617a679d8d4407f8a40d93a8ccfa10f479e91af4965fa8b24a47646d",
    "run_competition.py": "0750a4d0822a3795f3faf48c5cf755a115473e49c7cb0f027688c5873fb39576",
    "test_competition.py": "50a67f1ae727950f624212cb927ba498f252fe9bdae95d2654c023eaeeb8e9c8",
}
EPS = 1e-12
TOL = 1e-10
PARAMETERS = {
    "seed": 20261106, "sample_size": 32768, "candidate_cap": 256, "max_exchanges": 20,
    "improvement_epsilon": EPS, "conflict": "any_shared_sample_point",
    "utility": "(n/M)*(rho*g*max(q)-delta-b)-1/M", "coefficients": [1, 1, 1, 1],
    "seed_rule": "first 8 bytes big-endian SHA256 of 20261106|scene|purpose",
    "sample_purpose": "sample", "shuffle_purpose": "dc_shuffle",
    "cap_rule": "floor linspace(0,K-1,256), before dedup",
    "optimization": "one positive-U greedy then at most 20 best 1/2 exchanges; local, not global optimality",
}
PREP_FIELDS = {"point_id", "coord", "prob", "masks", "confidence", "dc_feat"}
TERMS = ("n", "q", "label", "mu", "class_mu", "rho", "g", "delta", "b", "confidence", "reward", "penalty", "U")
PRED_FIELDS = {"point_id", "sample_point_id", "predictions", "candidate_ids", "candidate_masks", "conflict", "partition_owner_index", "partition_owner_original_id", "dc_shuffle_permutation"}
PRED_FIELDS |= {prefix + term for prefix in ("main_", "shuffle_") for term in TERMS}
REPORT = {
    "audit_status": "running", "scene_whitelist": list(SCENES), "branches": list(BRANCHES),
    "prepared_root_sha256_expected": PREP_SHA, "independent_auditor": True,
    "producer_imported_or_executed": False, "new_method_predictions_generated": False,
    "gpu_used": False, "locked_val_or_support_scene_read": False,
    "provenance_status": "legacy_cache_provenance_partial", "formal_eligible": False,
    "checks": [], "failures": [], "hash_checks": {}, "scene_audits": {},
    "scope_limits": [
        "Checks saved decisions/utility and set traces; does not rerun feature extraction, utility feature-moment estimation or producer optimizer.",
        "Sealing/hash/source control-flow evidence supports prediction-before-GT ordering; saved files alone do not constitute a runtime information-flow proof.",
        "Input hashes freeze observed legacy cache bytes, not missing historical model/run provenance.",
    ],
}
READS = set()
STAMPS = {}
EXPECTED = {}


def ensure(condition, message):
    if not bool(condition):
        raise ValueError(message)


def check(name, condition, detail=None):
    ok = bool(condition)
    row = {"name": name, "passed": ok}
    if detail is not None:
        row["detail"] = detail
    REPORT["checks"].append(row)
    if not ok:
        REPORT["failures"].append(row)
    return ok


def digest(path):
    path = Path(path)
    READS.add(str(path))
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bind(path, expected):
    path = Path(path)
    key = str(path)
    if key in EXPECTED:
        ensure(EXPECTED[key] == expected, "Conflicting expected SHA: " + key)
        return
    ensure(len(expected) == 64 and all(c in "0123456789abcdef" for c in expected), "Invalid SHA")
    before = path.stat()
    actual = digest(path)
    after = path.stat()
    ensure((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), "File changed while hashing: " + key)
    REPORT["hash_checks"][key] = {"expected": expected, "actual": actual, "passed": actual == expected}
    ensure(actual == expected, "SHA mismatch: " + key)
    EXPECTED[key] = expected
    STAMPS[key] = (after.st_size, after.st_mtime_ns)


def jread(path):
    READS.add(str(path))
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jsha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def npread(path, allowed, selected=None):
    READS.add(str(path))
    with np.load(path, allow_pickle=False) as f:
        ensure(len(f.files) == len(set(f.files)) and set(f.files) == set(allowed), "NPZ field boundary: " + str(path))
        keys = list(allowed if selected is None else selected)
        ensure(set(keys) <= set(allowed), "Array read outside whitelist")
        return {k: f[k] for k in keys}


def exact(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b))


def near(a, b, atol=TOL):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.allclose(a, b, rtol=1e-10, atol=atol))


def seed(scene, purpose):
    text = ("20261106|" + scene + "|" + purpose).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


def permitted_hashed_inputs(manifest):
    allowed = {str(DEV / "run.json"), str(PREP / "manifest.json")}
    allowed |= {str(CODE / name) for name in SOURCE_SHA}
    for scene in SCENES:
        allowed |= {str(DEV / "scenes" / scene / x) for x in ("commit.json", "query.npz")}
        allowed.add(str(PREP / "inputs" / (scene + ".npz")))
        allowed.add(str(DEV / "evaluator" / ("targets_" + scene + ".npz")))
        allowed.add(str(Path("/datasets/public/ScanNet200/train") / scene / "coord.npy"))
        for folder in ("isbnet_clsagnostic_scannet200", "dc_feat_scannet200"):
            allowed.add(str(Path("/chencen005/users/duqifei/open3dis_data/Dataset/Scannet200/Scannet200_3D/val") / folder / (scene + ".pth")))
            allowed.add(str(Path("/chencen005/users/duqifei/open3dis_data/Scannet200_3D") / folder / (scene + ".pth")))
    return allowed


def metric(cm):
    row_count, col_count = cm.sum(axis=1), cm.sum(axis=0)
    tp = np.diag(cm)[:12]
    denominator = row_count[:12] + col_count[:12] - tp
    per_class = np.zeros(12, dtype=np.float64)
    good = denominator != 0
    per_class[good] = 100.0 * tp[good] / denominator[good]
    return {"macro_iou": float(np.mean(per_class)), "class_iou": per_class.tolist(),
            "target_counts": row_count[:12].tolist(), "prediction_counts": col_count.tolist(),
            "classes_present": bool(np.all(row_count[:12] > 0))}


def metric_matches(saved, actual):
    return (near(saved["macro_iou"], actual["macro_iou"]) and near(saved["class_iou"], actual["class_iou"])
            and saved["target_counts"] == actual["target_counts"] and saved["prediction_counts"] == actual["prediction_counts"]
            and saved["classes_present"] == actual["classes_present"])


def feasible(chosen, adjacency):
    return len(chosen) == len(set(chosen)) and not adjacency[np.ix_(chosen, chosen)].any()


def verify_greedy(chosen, score, adjacency, ids, positives):
    selected, valid = set(), True
    for i in sorted(range(len(ids)), key=lambda q: (-float(score[q]), int(ids[q]))):
        eligible = (not positives or score[i] > EPS) and not any(adjacency[i, q] for q in selected)
        actual = i in chosen
        valid &= actual == eligible
        if actual:
            selected.add(i)
    return valid and selected == set(chosen)


def check_trace(scene, name, initial, final, trace, score, adjacency, ids):
    """Check saved transitions only; another auditor owns exchange enumeration."""
    idmap = {int(v): i for i, v in enumerate(ids)}
    selected = set(initial)
    good, failures = True, []
    for step, record in enumerate(trace):
        add_ids, remove_ids = record["added_ids"], record["removed_ids"]
        ensure(all(v in idmap for v in add_ids + remove_ids + record["selected_ids"]), scene + ": trace unknown candidate")
        add, remove = {idmap[v] for v in add_ids}, {idmap[v] for v in remove_ids}
        before = sum(float(score[i]) for i in sorted(selected))
        must_remove = {q for q in selected if any(adjacency[a, q] for a in add)}
        proposed = (selected - remove) | add
        after = sum(float(score[i]) for i in sorted(proposed))
        valid = (record["iteration"] == step and 1 <= len(add) <= 2 and len(add) == len(add_ids)
                 and not (add & selected) and feasible(sorted(add), adjacency)
                 and remove == must_remove and feasible(sorted(proposed), adjacency)
                 and after - before > 0 and record["net_gain"] > EPS
                 and near(record["objective_before"], before) and near(record["objective_after"], after)
                 and near(record["net_gain"], after-before) and near(record["actual_objective_gain"], after-before)
                 and record["selected_ids"] == [int(ids[i]) for i in sorted(proposed)])
        good &= valid
        if not valid:
            failures.append(step)
        selected = proposed
    check(scene + "/" + name + "/trace", good and len(trace) <= 20 and selected == set(final),
          {"steps": len(trace), "bad_steps": failures, "exchange_enumeration_repeated": False})
    return {"steps": len(trace), "gain": float(np.sum(score[final]) - np.sum(score[initial])),
            "final_feasible": bool(feasible(final, adjacency)), "exchange_enumeration_repeated": False}


def audit_mechanism(scene, data, saved, rec):
    n = len(data["point_id"])
    p, full_masks = data["prob"], data["masks"]
    ensure(data["point_id"].shape == (n,) and exact(data["point_id"], np.arange(n)), "Prepared raw IDs")
    ensure(p.shape == (n, 57) and full_masks.ndim == 2 and full_masks.shape[1] == n and full_masks.dtype == bool, "Prepared shape")
    ensure(saved["predictions"].shape == (7, n) and saved["predictions"].dtype.kind in "iu", "Saved prediction shape")
    pred = saved["predictions"]
    ensure(np.all((pred >= 0) & (pred < 57)), "Prediction outside 57 classes")
    check(scene + "/point_id", exact(saved["point_id"], data["point_id"]))
    source = p.argmax(axis=1)
    check(scene + "/source_equals_p0_argmax", exact(pred[0], source))
    sample = saved["sample_point_id"]
    expected_sample = np.sort(np.random.default_rng(seed(scene, "sample")).choice(n, min(n, 32768), replace=False))
    ensure(exact(sample, expected_sample), "Sample must follow frozen GT-free seed rule")
    m = len(sample)
    outside = np.ones(n, dtype=bool)
    outside[sample] = False
    check(scene + "/all_branches_outside_sample_source", bool(np.all(pred[:, outside] == source[outside])))
    check(scene + "/sample_metadata", rec["sample_seed"] == seed(scene, "sample") and rec["shuffle_seed"] == seed(scene, "dc_shuffle")
          and rec["n_points"] == n and rec["sample_points"] == m and near(rec["sample_fraction"], m/n))
    permutation = np.random.default_rng(seed(scene, "dc_shuffle")).permutation(m)
    check(scene + "/shuffle_permutation", exact(permutation, saved["dc_shuffle_permutation"]))

    capped = np.linspace(0, len(full_masks)-1, 256, dtype=np.int64) if len(full_masks) > 256 else np.arange(len(full_masks))
    capset, seen, wanted, filtering = set(capped.tolist()), {}, [], []
    for original in range(len(full_masks)):
        row = {"original_id": original}
        if original not in capset:
            row["status"] = "cap_not_selected"
        else:
            mask = full_masks[original, sample]
            size = int(mask.sum())
            row["sample_points"] = size
            key = np.packbits(mask).tobytes()
            if size == 0:
                row["status"] = "empty_on_sample"
            elif key in seen:
                row.update(status="duplicate_on_sample", kept_original_id=seen[key])
            else:
                seen[key] = original
                wanted.append(original)
                row["status"] = "retained"
        filtering.append(row)
    ids = saved["candidate_ids"]
    ensure(exact(ids, wanted), "Candidate filtering changes raw IDs")
    masks = saved["candidate_masks"]
    ensure(masks.shape == (len(ids), m) and masks.dtype == bool, "Candidate mask shape")
    check(scene + "/candidate_masks", exact(masks, full_masks[ids][:, sample]))
    check(scene + "/filtering_records", rec["filtering"] == filtering and rec["input_candidates"] == len(full_masks) and rec["retained_candidates"] == len(ids))
    k = len(ids)
    # Independent any-intersection construction, without calling producer packbits code.
    adjacency = np.zeros((k, k), dtype=bool)
    for i in range(k):
        for j in range(i):
            adjacency[i, j] = adjacency[j, i] = bool(np.logical_and(masks[i], masks[j]).any())
    check(scene + "/strict_conflicts", exact(adjacency, saved["conflict"]))
    conf = data["confidence"][ids]
    rank = np.asarray([(np.sum(conf < x) + .5*np.sum(conf == x))/k for x in conf]) if k else np.empty(0)
    sizes = masks.sum(axis=1)
    psmall = p[sample].astype(np.float64)
    expected_q = np.asarray([psmall[mask].mean(axis=0) for mask in masks]).reshape(k, 57)
    expected_label = expected_q.argmax(axis=1)
    expected_delta = np.asarray([np.mean(psmall[mask].max(axis=1)-psmall[mask, expected_label[i]]) for i, mask in enumerate(masks)])
    term_report = {}
    for prefix in ("main_", "shuffle_"):
        u = {key: saved[prefix+key] for key in TERMS}
        dims = {"n": (k,), "q": (k, 57), "label": (k,), "mu": (k, 32), "class_mu": (k, 57, 32)}
        dims.update({key: (k,) for key in TERMS if key not in dims})
        ensure(all(u[key].shape == shape for key, shape in dims.items()), "Saved utility shapes")
        ensure(all(np.isfinite(v).all() for v in u.values()), "Nonfinite saved utility")
        g = np.einsum("ij,ij->i", u["mu"], u["mu"])
        b = np.sum(u["q"] * np.sum((u["class_mu"] - u["mu"][:, None, :])**2, axis=2), axis=1)
        reward = rank * g * expected_q.max(axis=1)
        formula = (sizes/m)*(reward - expected_delta - b) - 1.0/m
        weighted_mu = np.sum(u["class_mu"]*u["q"][:, :, None], axis=1)
        # With unchanged float32 source probabilities, row sums are only
        # approximately one. Unit-normalized f implies the componentwise bound
        # |sum_c q_c mu_c - mu| <= mean_i |sum_c p_ic - 1|.
        mass_error = np.abs(psmall.sum(axis=1)-1.0)
        mass_bound = np.asarray([mass_error[mask].mean() for mask in masks])
        moment_error = np.max(np.abs(weighted_mu-u["mu"]),axis=1) if k else np.empty(0)
        ok = (exact(u["n"], sizes) and near(u["q"], expected_q) and exact(u["label"], expected_label)
              and near(u["confidence"], conf) and near(u["rho"], rank) and near(u["delta"], expected_delta)
              and near(u["g"], g) and near(u["b"], b) and near(u["reward"], reward)
              and near(u["penalty"], np.full(k, 1.0/m)) and near(u["U"], formula)
              and bool(np.all(moment_error <= mass_bound + TOL) and np.all(g <= 1 + TOL) and np.all(b >= -TOL)))
        check(scene + "/" + prefix + "saved_utility_algebra", ok)
        term_report[prefix] = {"positive_count": int((u["U"] > EPS).sum()),
                               "max_formula_error": float(np.max(np.abs(u["U"]-formula))) if k else 0.0,
                               "max_weighted_moment_error": float(moment_error.max()) if k else 0.0,
                               "max_probability_mass_bound": float(mass_bound.max()) if k else 0.0}

    idmap = {int(v): i for i, v in enumerate(ids)}
    branches = rec["branches"]
    ensure(len(branches) == 7 and [b["name"] for b in branches] == list(BRANCHES), "Branch order")
    chosen = []
    for b in branches:
        ensure(len(set(b["selected_ids"])) == len(b["selected_ids"]) and all(x in idmap for x in b["selected_ids"]), "Selected ID invalid")
        chosen.append([idmap[x] for x in b["selected_ids"]])
    ensure(not chosen[0], "Source selects no proposals")
    owner = np.full(m, -1, dtype=np.int64)
    for point in range(m):
        covering = np.flatnonzero(masks[:, point])
        if len(covering):
            owner[point] = min(covering, key=lambda i: (-float(conf[i]), int(ids[i])))
    check(scene + "/partition_owner", exact(owner, saved["partition_owner_index"]))
    orig_owner = np.full(m, -1, dtype=np.int64)
    if k:
        orig_owner[owner >= 0] = ids[owner[owner >= 0]]
    check(scene + "/partition_owner_raw_id", exact(orig_owner, saved["partition_owner_original_id"]))
    partitions = sorted(set(owner[owner >= 0].tolist()))
    check(scene + "/partition_selected_set", chosen[1] == partitions and chosen[2] == partitions)
    for index in partitions:
        points = sample[owner == index]
        label_majority = np.bincount(source[points], minlength=57).argmax()
        # Producer uses source float32 arithmetic for fixed partition probpool.
        label_pool = p[points].mean(axis=0).argmax()
        check(scene + "/partition_labels_" + str(int(ids[index])), bool(np.all(pred[1, points] == label_majority) and np.all(pred[2, points] == label_pool)))
    uncovered_partition = sample[owner < 0]
    check(scene + "/partition_uncovered_source", bool(np.all(pred[1:3, uncovered_partition] == source[uncovered_partition])))
    check(scene + "/confidence_greedy_contract", verify_greedy(chosen[3], conf, adjacency, ids, False))
    check(scene + "/same_cost_greedy_contract", verify_greedy(chosen[4], saved["main_U"], adjacency, ids, True))
    ensure(all(v in idmap for v in rec["shuffle_initial_ids"]), "Shuffle initial unknown ID")
    shuffle_initial = [idmap[v] for v in rec["shuffle_initial_ids"]]
    check(scene + "/shuffle_greedy_contract", verify_greedy(shuffle_initial, saved["shuffle_U"], adjacency, ids, True))
    check(scene + "/greedy_initial_ids", rec["greedy_initial_ids"] == branches[4]["selected_ids"])
    for branch in range(7):
        b = branches[branch]
        u = saved["shuffle_U"] if branch == 6 else saved["main_U"]
        selected = chosen[branch]
        is_disjoint = bool(feasible(selected, adjacency))
        check(scene + "/branch_" + str(branch) + "_record",
              b["changed_from_source"] == int(np.count_nonzero(pred[branch] != source))
              and b["original_proposals_disjoint"] == is_disjoint and b["output_regions_disjoint"] is True
              and near(b["objective_original_U"], float(u[selected].sum()))
              and b["set_semantics"] == ("clipped_ownership_partitions" if branch in (1, 2) else "original_proposals"))
        if branch < 5:
            check(scene + "/branch_" + str(branch) + "_no_exchange", b["exchanges"] == [])
        if branch >= 3:
            check(scene + "/branch_" + str(branch) + "_feasible", is_disjoint)
            covered = np.zeros(m, dtype=bool)
            for i in selected:
                covered |= masks[i]
                check(scene + "/branch_" + str(branch) + "_label_" + str(int(ids[i])), bool(np.all(pred[branch, sample[masks[i]]] == saved["main_label"][i])))
            check(scene + "/branch_" + str(branch) + "_uncovered_source", bool(np.all(pred[branch, sample[~covered]] == source[sample[~covered]])))
    traces = {
        "main": check_trace(scene, "main", chosen[4], chosen[5], branches[5]["exchanges"], saved["main_U"], adjacency, ids),
        "shuffle": check_trace(scene, "shuffle", shuffle_initial, chosen[6], branches[6]["exchanges"], saved["shuffle_U"], adjacency, ids),
    }
    check(scene + "/objective_gains", near(rec["main_score_gain"], traces["main"]["gain"]) and near(rec["shuffle_score_gain"], traces["shuffle"]["gain"]))
    structure = False
    for i in range(k):
        neighbors = np.flatnonzero(adjacency[i])
        if any(not adjacency[j, z] for a, j in enumerate(neighbors) for z in neighbors[a+1:]):
            structure = True
            break
    witness = rec["competition_structure_witness"]
    witness_ok = witness is None if not structure else (isinstance(witness, list) and len(witness) == 3 and all(v in idmap for v in witness))
    if structure and witness_ok:
        a, b, c = [idmap[v] for v in witness]
        witness_ok = len({a,b,c}) == 3 and adjacency[a,b] and adjacency[a,c] and not adjacency[b,c]
    check(scene + "/competition_witness", witness_ok)
    positive = [int(ids[i]) for i in range(k) if saved["main_U"][i] > EPS and np.any(source[sample[masks[i]]] != saved["main_label"][i])]
    triggers = {"competition_structure": structure, "positive_U_changes_source": bool(positive),
                "exchange_changes_set_and_prediction": set(chosen[5]) != set(chosen[4]) and bool(np.any(pred[5] != pred[4]))}
    check(scene + "/GT_free_triggers", rec["GT_free_triggers"] == triggers and rec["positive_U_action_ids"] == positive
          and rec["positive_U_count"] == int((saved["main_U"] > EPS).sum()) and rec["all_nonpositive"] == (not bool((saved["main_U"] > EPS).any())))
    REPORT["scene_audits"][scene] = {
        "n_points": n, "sample_points": m, "sample_fraction": m/n, "input_candidates": len(full_masks), "retained_candidates": k,
        "outside_sample_source_exact": bool(np.all(pred[:, outside] == source[outside])),
        "GT_free_triggers_recomputed": triggers, "trace": traces, "utility_algebra": term_report,
        "selected_counts": [len(s) for s in chosen], "changed_points": [int(np.count_nonzero(row != source)) for row in pred],
    }
    return pred.copy(), sample.copy(), saved["point_id"].copy(), triggers


def audit():
    bind(PREP / "manifest.json", PREP_SHA)
    bind(DEV / "run.json", DEV_SHA)
    bind(PROBE / "summary.json", SUMMARY_SHA)
    manifest, devrun, summary = jread(PREP / "manifest.json"), jread(DEV / "run.json"), jread(PROBE / "summary.json")
    sealpath = PROBE / "prediction_seal.json"
    bind(sealpath, summary["prediction_seal_sha256"])
    seal = jread(sealpath)
    check("root_prepared_identity", manifest["status"] == "completed" and manifest["conditional_probe_allowed"] is True and manifest["scenes"] == list(SCENES))
    check("source_dev_identity", devrun["identity_sha256"] == jsha(devrun["identity"]) and devrun["status"] == "completed"
          and devrun["identity"]["partition"] == "development" and devrun["identity"]["split"] == "train"
          and [r["scene"] for r in devrun["identity"]["scenes"]] == list(SCENES))
    ensure(seal["scenes"] == list(SCENES) and seal["branches"] == list(BRANCHES), "Seal fixed scene/branch identity")
    expected_artifacts = {"scenes/"+s+"/"+name for s in SCENES for name in ("predictions.npz", "selection.json")}
    ensure(set(seal["artifacts"]) == expected_artifacts, "Seal must contain exactly 14 products")
    ensure(set(summary["artifact_sha256"]) == expected_artifacts | {"evaluation.npz"}, "Summary artifact set")
    check("seal_before_GT_and_fixed_parameters", seal["predictions_before_GT"] is True and seal["prepared_manifest_sha256"] == PREP_SHA
          and seal["parameters"] == PARAMETERS and summary["parameters"] == PARAMETERS)
    check("partial_provenance_only", all(d["provenance_status"] == "legacy_cache_provenance_partial" and
          all(d[k] is False for k in ("formal_eligible", "method_success", "unlock_locked_validation")) for d in (manifest, seal, summary)))
    check("prepare_input_stability_record", manifest["all_inputs_unchanged"] is True and manifest["input_sha256_before"] == manifest["input_sha256_after"])
    check("source_file_tables", manifest["source_sha256"] == {k:SOURCE_SHA[k] for k in ("prepare_inputs.py","test_prepare.py")}
          and seal["source_sha256"] == summary["source_sha256"] == {k:SOURCE_SHA[k] for k in ("run_competition.py","test_competition.py")})
    allow = permitted_hashed_inputs(manifest)
    target_paths = {str(DEV / "evaluator" / ("targets_"+s+".npz")) for s in SCENES}
    ensure(not set(seal["input_sha256"]) & target_paths, "GT target is included in pre-GT seal inputs")
    ensure(set(summary["input_sha256"]) == set(seal["input_sha256"]) | target_paths, "Summary input set differs beyond authorized targets")
    ensure(all(summary["input_sha256"][p] == h for p,h in seal["input_sha256"].items()), "Summary changes seal inputs")
    for table in (manifest["input_sha256_before"], seal["input_sha256"]):
        ensure(set(table) <= allow and not (set(table) & target_paths), "Input hashing path outside scene/source whitelist")
        for p, h in table.items():
            bind(p, h)
    for name, h in SOURCE_SHA.items():
        bind(CODE / name, h)
    for relative, h in seal["artifacts"].items():
        ensure(summary["artifact_sha256"][relative] == h, "Summary disagrees with seal")
        bind(PROBE / relative, h)
    bind(PROBE / "evaluation.npz", summary["artifact_sha256"]["evaluation.npz"])
    for s in SCENES:
        relative = "inputs/"+s+".npz"
        bind(PREP / relative, manifest["output_sha256"][relative])
    REPORT["seal_products_verified_before_target_read"] = 14
    REPORT["all_four_producer_source_hashes_verified"] = True
    REPORT["source_hashes"] = SOURCE_SHA
    REPORT["prepared_root_sha256_actual"] = EXPECTED[str(PREP / "manifest.json")]
    commits, predictions, samples, point_ids, triggers = {}, {}, {}, {}, {}
    for s in SCENES:
        c = jread(DEV / "scenes" / s / "commit.json")
        commits[s] = c
        ensure(c["scene"] == s and c["status"] == "committed" and c["identity_sha256"] == devrun["identity_sha256"], "Commit identity")
        ensure(c["evaluator_files"] == manifest["evaluator_files_metadata"][s] and set(c["evaluator_files"]) == {"evaluator/targets_"+s+".npz"}, "Target authorization")
        data = npread(PREP / "inputs" / (s+".npz"), PREP_FIELDS, ("point_id","prob","masks","confidence"))
        saved = npread(PROBE / "scenes" / s / "predictions.npz", PRED_FIELDS)
        rec = jread(PROBE / "scenes" / s / "selection.json")
        check(s+"/selection_equals_summary", rec == summary["scene_diagnostics"][s])
        ensure(len(data["point_id"]) == c["n_points"] == manifest["scene_records"][s]["n_points"], "Point count provenance")
        predictions[s], samples[s], point_ids[s], triggers[s] = audit_mechanism(s, data, saved, rec)
        del data, saved
        print("[audit] geometry_and_saved_decisions", s, flush=True)
    REPORT["GT_free_checks_complete_before_target_read_seconds"] = time.monotonic()-START
    check("coverage_totals", summary["coverage"] == {
        "total_original_points": sum(len(point_ids[s]) for s in SCENES), "total_sample_points": sum(len(samples[s]) for s in SCENES)})

    cms = np.zeros((7,7,57,57), dtype=np.int64)
    sample_cms = np.zeros_like(cms)
    pair = np.zeros((7,7,7,3,12), dtype=np.int64)
    for si, s in enumerate(SCENES):
        path = DEV / "evaluator" / ("targets_"+s+".npz")
        expected = commits[s]["evaluator_files"]["evaluator/targets_"+s+".npz"]
        ensure(summary["input_sha256"][str(path)] == expected, "Summary target binding mismatch")
        bind(path, expected)
        target = npread(path, {"point_id","target"})
        ensure(exact(target["point_id"], point_ids[s]), "Target raw point identity")
        y = target["target"]
        ensure(y.shape == (len(point_ids[s]),) and y.dtype.kind in "iu" and np.all((y >= -1) & (y < 12)), "Unauthorized target class")
        valid = y >= 0
        labels = y[valid].astype(np.int64)
        pred = predictions[s][:, valid]
        correct = pred == labels[None,:]
        for b in range(7):
            np.add.at(cms[si,b], (labels, pred[b]), 1)
            sub = samples[s]
            sub = sub[y[sub] >= 0]
            np.add.at(sample_cms[si,b], (y[sub], predictions[s][b,sub]), 1)
        for ref in range(7):
            for b in range(7):
                categories = ((~correct[ref]) & correct[b], correct[ref] & (~correct[b]),
                              (~correct[ref]) & (~correct[b]) & (pred[ref] != pred[b]))
                for t, hit in enumerate(categories):
                    pair[si,ref,b,t] = np.bincount(labels[hit], minlength=12)
        check(s+"/authorized_base_counts", cms[si,0].sum(axis=1)[:12].tolist() == commits[s]["base_counts"])
        REPORT["scene_audits"][s]["authorized_base_points"] = int(valid.sum())
        REPORT["scene_audits"][s]["sample_authorized_base_points"] = int((y[samples[s]] >= 0).sum())
        del target, pred, y
        print("[audit] saved_prediction_evaluation", s, flush=True)
    evaluation = npread(PROBE / "evaluation.npz", {"cm","pair_changes","sample_cm","scene","branch"})
    ensure(exact(evaluation["scene"], SCENES) and exact(evaluation["branch"], BRANCHES), "Evaluation axes")
    check("all_49_confusion_matrices_exact", exact(cms, evaluation["cm"]), {"shape": list(cms.shape)})
    check("all_343_pairwise_class_change_tensors_exact", exact(pair, evaluation["pair_changes"]), {"shape": list(pair.shape)})
    check("all_49_sample_confusion_matrices_exact", exact(sample_cms, evaluation["sample_cm"]), {"shape": list(sample_cms.shape)})
    pooled = cms.sum(axis=0)
    mets = [metric(cm) for cm in pooled]
    rows = []
    for b in range(7):
        saved = summary["results"][b]
        total = pair[:,0,b].sum(axis=0)
        ok = (saved["index"] == b and saved["branch"] == BRANCHES[b] and metric_matches(saved,mets[b])
              and exact(saved["cm"], pooled[b]) and exact(saved["corrected"], total[0])
              and exact(saved["damaged"], total[1]) and exact(saved["wrong_to_wrong"], total[2]))
        for si,s in enumerate(SCENES):
            sr = saved["per_scene"][s]
            ok &= (metric_matches(sr,metric(cms[si,b])) and exact(sr["corrected"],pair[si,0,b,0])
                   and exact(sr["damaged"],pair[si,0,b,1]) and exact(sr["wrong_to_wrong"],pair[si,0,b,2]))
        check("summary_branch_"+BRANCHES[b], ok)
        rows.append({"branch":BRANCHES[b], **mets[b], "corrected":int(total[0].sum()),
                     "damaged":int(total[1].sum()), "wrong_to_wrong":int(total[2].sum()),
                     "net_corrected":int(total[0].sum()-total[1].sum())})
    best = sorted((1,2,3,4), key=lambda b:(-mets[b]["macro_iou"],b))[0]
    check("best_ordinary_control", summary["best_control_index"] == best and summary["best_control"] == BRANCHES[best])
    comparisons = {}
    for ref in (0,best,6):
        values = pair[:,ref,5]
        totals = values.sum(axis=0)
        net = values[:,0].sum(axis=1)-values[:,1].sum(axis=1)
        comp = {"reference_index":ref,"delta_macro_iou":mets[5]["macro_iou"]-mets[ref]["macro_iou"],
                "corrected":int(totals[0].sum()),"damaged":int(totals[1].sum()),"wrong_to_wrong":int(totals[2].sum()),
                "net_corrected":int(net.sum()),"class_corrected":totals[0].tolist(),"class_damaged":totals[1].tolist(),
                "class_wrong_to_wrong":totals[2].tolist(),"positive_net_scenes":int((net>0).sum()),"per_scene":{}}
        for si,s in enumerate(SCENES):
            comp["per_scene"][s] = {"net_corrected":int(net[si]),"corrected":int(values[si,0].sum()),
                 "damaged":int(values[si,1].sum()),"delta_macro_iou":metric(cms[si,5])["macro_iou"]-metric(cms[si,ref])["macro_iou"]}
        saved = summary["main_comparisons"][BRANCHES[ref]]
        ok = set(saved) == set(comp)
        for key,value in comp.items():
            if key == "per_scene":
                for s,row in value.items():
                    ok &= all(near(saved[key][s][k],v) for k,v in row.items())
            else:
                ok &= near(saved[key],value)
        check("main_comparison_"+BRANCHES[ref],ok)
        comparisons[BRANCHES[ref]] = comp
    global_triggers = {key:any(triggers[s][key] for s in SCENES) for key in triggers[SCENES[0]]}
    source,control,shuffle = [comparisons[BRANCHES[i]] for i in (0,best,6)]
    gates = {
        "all_12_base_present":mets[0]["classes_present"],
        "GT_free_all_three":all(global_triggers.values()),
        "versus_source":source["delta_macro_iou"]>0 and source["net_corrected"]>=0,
        "versus_best_control":control["delta_macro_iou"]>0 and control["positive_net_scenes"]>=5,
        "versus_shuffle":shuffle["delta_macro_iou"]>0 and shuffle["positive_net_scenes"]>=5,
    }
    decision = "continue_conditional" if all(gates.values()) else "stop"
    check("global_GT_free_triggers",summary["GT_free_triggers"] == global_triggers)
    check("final_fixed_gates_and_decision",summary["gates"] == gates and summary["decision"] == decision)
    check("completed_run_binding",summary["status"] == "completed" and summary["completed"] is True
          and jread(PROBE/"run.json")["decision"] == decision and jread(PROBE/"run.json")["status"] == "completed")
    REPORT["recomputed"] = {"decision":decision,"gates":gates,"GT_free_triggers":global_triggers,
                            "best_control":BRANCHES[best],"results":rows,"main_comparisons":comparisons,
                            "coverage":summary["coverage"],"cm":cms.tolist(),"pair_changes":pair.tolist(),"sample_cm":sample_cms.tolist()}
    for path,stamp in STAMPS.items():
        st = Path(path).stat()
        ensure((st.st_size,st.st_mtime_ns) == stamp,"Input/artifact changed during audit: "+path)
    check("all_hashed_inputs_stat_stable_during_audit",True,{"files":len(STAMPS)})
    REPORT["audit_status"] = "passed" if not REPORT["failures"] else "failed"
    REPORT["method_decision_is_not_audit_verdict"] = True
    REPORT["method_success"] = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    ensure(output.parent.resolve() == (RUNS/"audits").resolve() and not output.exists(), "Output must be a new audits JSON")
    output.parent.mkdir(parents=True,exist_ok=True)
    REPORT["audit_script_path"] = str(Path(__file__).resolve())
    REPORT["audit_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    code = 0
    try:
        audit()
        if REPORT["audit_status"] != "passed":
            code = 1
    except Exception as error:
        REPORT["audit_status"] = "incomplete_timeout" if isinstance(error,TimeoutError) else "failed"
        REPORT["fatal_error"] = {"type":type(error).__name__,"message":str(error),"traceback":traceback.format_exc()}
        code = 2
    finally:
        signal.alarm(0)
        REPORT["files_read_or_hashed"] = sorted(READS)
        REPORT["runtime"] = {"elapsed_seconds":time.monotonic()-START,"wall_limit_seconds":180,
                             "internal_deadline_seconds":175,"cpu_affinity":sorted(os.sched_getaffinity(0)),
                             "thread_env":{k:os.environ[k] for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","CUDA_VISIBLE_DEVICES")},
                             "numpy_version":np.__version__,"exit_code":code}
        with output.open("x",encoding="utf-8") as f:
            json.dump(REPORT,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write("\n")
        print(json.dumps({"audit_status":REPORT["audit_status"],"failures":len(REPORT["failures"]),
                          "fatal_error":REPORT.get("fatal_error",{}).get("message"),
                          "recomputed_decision":REPORT.get("recomputed",{}).get("decision"),
                          "seconds":REPORT["runtime"]["elapsed_seconds"],"output":str(output)},ensure_ascii=False))
    raise SystemExit(code)
