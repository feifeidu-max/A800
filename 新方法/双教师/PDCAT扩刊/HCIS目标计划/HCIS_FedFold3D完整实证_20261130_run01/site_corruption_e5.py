"""Site-rate E5 CPU experiment; independent from the existing row-rate experiment.

First: python -I -B site_corruption_e5.py --dual-r1 --new-heads-scratch
Then:  python -I -B site_corruption_e5.py --dual-rest --heads-scratch <printed scratch>
       python -I -B site_corruption_e5.py --hop3d --heads-scratch <printed scratch>
Without a heads scratch only aggregate evidence is emitted. No query data is opened.
"""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from time import perf_counter
from types import ModuleType

THREAD_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
if __name__ == "__main__":
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise SystemExit("Use python -I -B")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in THREAD_VARS:
        os.environ[var] = "1"

import numpy as np

SCHEMA = "hcis_fedfold_e5_site_corruption_v1"
HEAD_SCHEMA = "hcis_fedfold_extra_readouts_v1"
D = 256
RATES = (10, 20, 30, 40)
MODES = ("semantic_near", "uniform_label")
ARMS = ("raw_sgca", "median_psd", "trimmed_psd", "loso_ce_mad")
SEED = 50101130
T = 1.0
MAD_MULTIPLIER, MAD_EPS, Q_SCALE, Q_FLOOR = 1.4826, 1e-12, 2.5, 0.05
BASE = "/chencen005/users/duqifei/hcis_fedfold_full_site_e5_readouts_20261130_"
SCOPE_REGEX = r"(?:dualteacher_sc200|hop3d_sc200|hop3d_scpp)_k5_r[1-5]"
OUTPUTS = {"dual-r1": "site_e5_dual_sc200_k5_r1.json", "dual-rest": "site_e5_dual_sc200_k5_r2r5_mtx.json",
           "hop3d": "site_e5_hop3d_k5_mtx.json"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def jbytes(obj):
    return (json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def module(name, code):
    m = ModuleType(name)
    m.__file__ = name + ".py"
    sys.modules[name] = m
    exec(compile(code, m.__file__, "exec"), m.__dict__)
    return m


def cpu_guard():
    require(sys.flags.isolated and sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and all(os.environ.get(v) == "1" for v in THREAD_VARS), "use isolated single-thread CPU mode")


def rfrac(pct, n):
    return (pct * n + 50) // 100


def build_plan(y, room, n_rooms, names, ops):
    """Never select the seeded first row of any original (room, class) pair."""
    ndx = {name: i for i, name in enumerate(names)}
    groups = ops.SEMANTIC_GROUPS_BY_NAMES[names]
    neighbors = {ndx[c]: tuple(ndx[t] for t in g if t != c) for g in groups for c in g}
    require(len(neighbors) == sum(map(len, groups)), "overlapping semantic groups")
    station_order = np.random.default_rng(SEED).permutation(n_rooms)
    row_rng, near_rng, uniform_rng = (np.random.default_rng(SEED + i) for i in (1, 2, 3))
    eligible_counts = np.zeros(n_rooms, dtype=np.int64)
    chosen_rooms, offsets = [], [0]
    positions = []
    for r in station_order:
        seen, eligible = set(), []
        for j in row_rng.permutation(np.flatnonzero(room == r)):
            c = int(y[j])
            if c not in seen:
                seen.add(c)
            elif c in neighbors:
                eligible.append(int(j))
        eligible_counts[r] = len(eligible)
        if eligible:
            chosen_rooms.append(int(r))
            positions.extend(eligible[:(len(eligible) + 1) // 2])
            offsets.append(len(positions))
    pos = np.asarray(positions, dtype=np.int64)
    near = np.asarray([near_rng.choice(neighbors[int(y[p])]) for p in pos], dtype=np.int64)
    uniform = uniform_rng.integers(0, len(names) - 1, size=len(pos), dtype=np.int64)
    uniform += uniform >= y[pos]
    require(len(pos) == len(np.unique(pos)) and np.all(near != y[pos]) and np.all(uniform != y[pos]), "bad attack plan")
    return np.asarray(chosen_rooms, dtype=np.int64), offsets, pos, dict(zip(MODES, (near, uniform))), eligible_counts


def ce(logits, label):
    z = (logits - logits.max(axis=1, keepdims=True)) / T
    return np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(label)), label]


def quality(residual):
    center = float(np.median(residual))
    mad = float(np.median(np.abs(residual - center)))
    scale = max(MAD_EPS, MAD_MULTIPLIER * mad)
    z = (residual - center) / scale
    q = Q_FLOOR + (1.0 - Q_FLOOR) * np.exp(-np.maximum(z, 0.0) / Q_SCALE)
    order = np.argsort(residual)
    require(np.isfinite(q).all() and np.all((q >= Q_FLOOR) & (q <= 1.0)) and np.all(np.diff(q[order]) <= 1e-12),
            "invalid MAD weights")
    return q, {"median_site_NLL": center, "MAD_site_NLL": mad, "scaled_MAD_with_floor": scale,
               "q_min": float(q.min()), "q_mean": float(q.mean()), "q_max": float(q.max()), "downweighted_stations": int((q < 1).sum())}


def fit_arms(ops, x, y_observed, room, n_rooms, k):
    """This routine does not receive clean-reference/held-out labels or attack flags."""
    blocks, _, _ = ops.room_blocks(x, y_observed, room, n_rooms, k)
    state = ops.ElasticState(k)
    for r, b in blocks.items():
        state.join(r, b)
    raw = state.fit()
    a = ops.row_weights(y_observed, room, n_rooms, k=k)
    cp = ops.compare(ops.solve(*ops.gram_rhs(x, y_observed, a, k)), raw)
    logits, solver_residual = ops.loso_scores(state, x, room)
    loss = ce(logits, y_observed)
    station_residual = np.bincount(room, weights=loss, minlength=n_rooms) / np.bincount(room, minlength=n_rooms)
    q, gate = quality(station_residual)
    arms = {"raw_sgca": (raw, {"central_check": cp})}
    for name in ("median_psd", "trimmed_psd"):
        arms[name] = ops.robust_control(blocks, name, k)
    for i, weight in enumerate(q):
        if weight < 1.0:
            state.set_quality(i, float(weight))
    gated = state.fit()
    a = ops.row_weights(y_observed, room, n_rooms, q, k=k)
    cp = ops.compare(ops.solve(*ops.gram_rhs(x, y_observed, a, k)), gated)
    require(abs(float(a.sum()) - 1.0) <= 1e-12 and np.all(state.rc >= 2), "gated reweighting changed coverage/mass")
    arms["loso_ce_mad"] = (gated, {"central_check": cp})
    return arms, logits, station_residual, q, {**gate, "max_loso_solver_residual": solver_residual}


def metrics(logits, labels, rooms):
    good = logits.argmax(axis=1) == labels
    loss = ce(logits, labels)
    _, inv = np.unique(rooms, return_inverse=True)
    classes = np.unique(labels)
    return {"NLL": float(loss.mean()), "station_macro_NLL": float(np.mean(np.bincount(inv, weights=loss) / np.bincount(inv))),
            "top1": float(good.mean()), "class_macro_top1_over_present_classes": float(np.mean([good[labels == c].mean() for c in classes]))}


def run_bank(bank, expected_holdout, ops):
    began = perf_counter()
    sites, room = np.unique(bank.rooms, return_inverse=True)
    k = bank.k
    test, _ = ops.support_holdout(bank.labels, room, len(sites), k)
    train = ~test
    require(test.any() and train.any(), "fixed holdout unavailable")
    train_sites, cr = np.unique(room[train], return_inverse=True)
    test_sites = np.unique(room[test])
    x, y = bank.features[train], bank.labels[train]
    tx, ty, tr = bank.features[test], bank.labels[test], room[test]
    n_rooms = len(train_sites)
    clean_pairs = ops.counts(y, cr, n_rooms, k) > 0
    require(np.all(clean_pairs.sum(axis=0) >= 2), "training does not support LOSO")
    holdout = {"training_rows": len(x), "held_out_rows": len(tx), "training_rooms": n_rooms,
               "held_out_rooms": len(test_sites), "overlap_rooms": len(np.intersect1d(train_sites, test_sites)),
               "clean_training_R_c": clean_pairs.sum(axis=0).tolist(), "evaluated_class_count": len(np.unique(ty))}
    require(holdout["overlap_rooms"] == 0 and all(holdout[f] == expected_holdout[f] for f in holdout),
            "room-disjoint support split does not match the earlier sealed matrix")
    schedule, offsets, positions, replacements, eligible_counts = build_plan(y, cr, n_rooms, bank.class_names, ops)
    eligible = eligible_counts > 0
    conditions, heads = [], {}
    for mode, pct in [("clean", 0)] + [(m, p) for m in MODES for p in RATES]:
        start = perf_counter()
        requested = rfrac(pct, n_rooms)
        n = min(requested, len(schedule))
        idx, take = positions[:offsets[n]], schedule[:n]
        observed = y.copy()
        if pct:
            observed[idx] = replacements[mode][:len(idx)]
        changed = observed != y
        station_flags = np.bincount(cr[changed], minlength=n_rooms) > 0
        anchors = ops.counts(y[~changed], cr[~changed], n_rooms, k) > 0
        require(changed.sum() == len(idx) and np.array_equal(np.flatnonzero(station_flags), np.sort(take))
                and np.array_equal(anchors, clean_pairs), "point/site pairing or clean anchors changed")
        arms, raw_oof, r, q, gate = fit_arms(ops, x, observed, cr, n_rooms, k)
        audit = {"site_AUROC_LOSO_CE_all_train_stations": ops.auc(r, station_flags),
                 "site_AUROC_LOSO_CE_among_eligible_stations": ops.auc(r[eligible], station_flags[eligible]),
                 "site_AUROC_MAD_downweight_all_train_stations": ops.auc(1.0 - q, station_flags),
                 "training_LOSO_raw_vs_observed_assignments": metrics(raw_oof, observed, cr),
                 "training_LOSO_raw_vs_preinjection_reference_diagnostic_only": metrics(raw_oof, y, cr),
                 "gt_corruption_used_only_for_posthoc_metrics": True, **gate}
        prefix = "clean" if not pct else f"{mode}__p{pct}"
        fit_metrics = {}
        for name in ARMS:
            fit, checks = arms[name]
            key = f"e5__site__{prefix}__{name}"
            heads[key] = fit.W
            fit_metrics[name] = {"key": key, "fit": fit.record(), "outer_oof_clean_support": metrics(tx @ fit.W, ty, tr), **checks}
        conditions.append({"attack": mode, "target_pct_of_all_training_stations": pct,
                           "status": "completed" if n == requested else "shortfall_in_eligible_stations",
                           "requested_stations": requested, "actually_corrupted_stations": n,
                           "actual_fraction_of_all_training_stations": n / n_rooms,
                           "actual_corrupted_points": len(idx), "actual_fraction_of_all_training_points": len(idx) / len(y),
                           "eligible_points_in_selected_stations": int(eligible_counts[take].sum()),
                           "retained_all_original_class_room_clean_anchors": True,
                           "observed_R_c": (ops.counts(observed, cr, n_rooms, k) > 0).sum(axis=0).tolist(),
                           "audit": audit, "arms": fit_metrics, "wall_seconds": perf_counter() - start})
    for pct in RATES:
        pair = [c for c in conditions if c["target_pct_of_all_training_stations"] == pct]
        require(all(pair[0][f] == pair[1][f] for f in ("actually_corrupted_stations", "actual_corrupted_points")), "unpaired attacks")
    return ({"status": "completed" if all(c["status"] == "completed" for c in conditions) else "partial",
             "holdout": {**holdout, "design": "same independent room-disjoint outer support fold as row-rate E5",
                         "held_out_labels_used_for_scoring_only": True},
             "eligible_training_stations": len(schedule), "eligible_training_points": int(eligible_counts.sum()),
             "cases": conditions, "wall_seconds": perf_counter() - began}, heads)


def protocol(ops):
    return {"blueprint_sections": {"station_corruption_schedule": 139, "LOSO_cross_entropy_and_MAD": "117-119"},
            "target_station_rates_pct": list(RATES), "denominator": "all training physical rooms, not eligible rooms or points",
            "station_count_rounding": "nearest integer, halves up; partial if eligible pool is too small",
            "station_sampling": "fixed seeded permutation filtered by >=1 eligible row; rates are nested prefixes",
            "eligibility": "semantic neighbor exists and the row is not the seeded clean anchor of its original class-room pair",
            "within_station_row_budget": "ceil(0.5 * eligible rows) in every attacked station; at least one by eligibility",
            "paired_attacks": "same room and row positions; native name-group neighbor or uniform over every other native class",
            "taxonomy_semantic_groups": {"ScanNet200": ops.SEMANTIC_GROUPS_BY_NAMES[ops.SC200_NAMES],
                                         "ScanNet++": ops.SEMANTIC_GROUPS_BY_NAMES[ops.SCPP_NAMES]},
            "station_order_seed": SEED, "anchor_and_position_seed": SEED + 1,
            "semantic_destination_seed": SEED + 2, "uniform_destination_seed": SEED + 3,
            "audit": "mean CE per room from a ridge fit which excluded the entire room; against observed assigned support labels",
            "gate": "q = floor + (1-floor)*exp(-max(0,(r-median(r))/max(eps,1.4826*MAD))/2.5); within-class renormalization",
            "MAD_multiplier": MAD_MULTIPLIER, "MAD_epsilon": MAD_EPS, "gate_scale": Q_SCALE, "weight_floor": Q_FLOOR,
            "gate_and_threshold_have_no_oracle_corruption_labels_or_holdout_inputs": True,
            "outer_oof": "single fixed independent outer support fold for every arm; not training-LOSO for robust arms",
            "NLL_temperature": T, "NLL_temperature_fitted": False, "source_fusion": False,
            "scope": "simulated support label corruption only; not a guarantee against arbitrary Byzantine attacks"}


def scratch_name(p):
    return isinstance(p, str) and re.fullmatch(re.escape(BASE) + r"[A-Za-z0-9]{8}", p)


def scratch_path(p):
    root = Path(p)
    require(scratch_name(p) and root.resolve(strict=True) == root and root.is_dir()
            and root.stat().st_uid == os.geteuid() and not root.stat().st_mode & 0o077, "not an owner-only site-E5 scratch")
    return root


def package(heads, scope, result, refs, exp, ids):
    names = list(heads)
    k = scope["local_classes"]
    require(len(names) == len(set(names)) == 36 and all(n.startswith("e5__site__") for n in names), "wrong site-E5 head axis")
    w = exp.f64(np.stack(list(heads.values())))
    b = np.zeros((len(names), k), dtype="<f8")
    valid = np.ones_like(b, dtype=bool)
    t, a = np.full(len(names), T, dtype="<f8"), np.ones(len(names), dtype="<f8")
    metadata = {**scope, "branches": names, "experiment": SCHEMA, "source_support_matrix_sha256": refs["matrix_sha256"],
                "fit_scope": "same fixed training-only rooms used by site-E5; never refitted on support holdout or query"}
    require(w.shape == (36, D, k) and np.isfinite(w).all(), "invalid site-E5 W")
    enumerated = {v["key"]: v["fit"]["W_sha256_fp64_le"] for c in result["cases"] for v in c["arms"].values()}
    records = []
    for i, name in enumerate(names):
        require(sha(w[i].tobytes()) == enumerated[name], "candidate differs from the site-evidence fit")
        records.append({"name": name, "W_sha256_fp64_le": enumerated[name], "head_sha256": exp.head_sha(w[i], b[i], valid[i], t[i], a[i])})
    blob = io.BytesIO()
    np.savez_compressed(blob, schema=np.array(HEAD_SCHEMA), metadata=np.array(jbytes(metadata).decode("ascii").strip()),
                        name=np.array(names), W=w, bias=b, class_valid=valid, temperature=t, alpha=a)
    data = blob.getvalue()
    with np.load(io.BytesIO(data), allow_pickle=False, max_header_size=4096) as archive:
        require(set(archive.files) == {"schema", "metadata", "name", "W", "bias", "class_valid", "temperature", "alpha"}
                and archive["schema"].item() == HEAD_SCHEMA and json.loads(archive["metadata"].item()) == metadata
                and archive["name"].tolist() == names and all(np.array_equal(archive[key], arr) for key, arr in
                    zip(("W", "bias", "class_valid", "temperature", "alpha"), (w, b, valid, t, a))), "head pack round-trip mismatch")
    return data, {"schema": SCHEMA + "_heads_seal", "status": "complete", "scope": metadata, "shape": list(w.shape),
                  "npz_sha256": sha(data), "npz_bytes": len(data), "heads": records, "source_code_sha256": ids,
                  "does_not_replace_existing_experiments_or_extra_packs": True}


def publish(root, key, data, seal):
    require(re.fullmatch(SCOPE_REGEX, key) and key == seal["scope"]["scope"]
            and len(data) == seal["npz_bytes"] <= 8 * 1024**2 and sha(data) == seal["npz_sha256"], "coefficient frame mismatch")
    dest = root / key
    dest.mkdir(mode=0o700)
    wp, sp = dest / "readouts.npz", dest / "seal.json"
    with wp.open("xb") as stream:
        stream.write(data)
    require(sha(wp.read_bytes()) == seal["npz_sha256"], "head read-back mismatch")
    record = jbytes(seal)
    with sp.open("xb") as stream:
        stream.write(record)
    return {"scope": key, "path": str(wp), "npz_sha256": seal["npz_sha256"], "seal_sha256": sha(record), "shape": seal["shape"]}


def inject_source(site_code):
    return ("import types, sys\n"
            "m=types.ModuleType('site_corruption_e5'); sys.modules[m.__name__]=m\n"
            f"exec(compile({site_code!r}, 'site_corruption_e5.py', 'exec'),m.__dict__)\n")


def upload(exp, site_code, scratch, key, data, seal):
    # One framed stream: exact executable source, a bounded coefficient manifest, then NPZ only.
    # The -c shim consumes only the source length and leaves the binary payload on stdin.
    runner = (inject_source(site_code) + f"m.receive({scratch!r},{key!r})\n").encode("ascii")
    meta = jbytes(seal)
    msg = struct.pack("<Q", len(runner)) + runner + struct.pack("<Q", len(meta)) + meta + data
    shim = "import sys,struct; s=sys.stdin.buffer; n,=struct.unpack('<Q',s.read(8)); assert 0<n<=250000; exec(compile(s.read(n),'site_e5_receive','exec'))"
    return json.loads(exp.ssh(exp.remote_python("-c", shim), msg))


def receive(scratch, key):
    cpu_guard()
    root = scratch_path(scratch)
    n, = struct.unpack("<Q", sys.stdin.buffer.read(8))
    require(0 < n <= 128 * 1024, "unbounded coefficient manifest")
    seal = json.loads(sys.stdin.buffer.read(n))
    data = sys.stdin.buffer.read(8 * 1024**2 + 1)
    print(json.dumps(publish(root, key, data, seal)), flush=True)


def collect(keys, refs, ops, reader, exp, ids, load, save_heads):
    cpu_guard()
    rows = []
    with ops.cpu_blas() as libraries:
        for key in keys:
            bank, ident = load(key)
            ref = refs[key]
            scope = exp.scope_info(key, ident, reader, bank.k)
            require(scope == ref["scope"] and len(bank.labels) == ref["rows"], "not the vetted original support bank")
            result, heads = run_bank(bank, ref["holdout"], ops)
            head_pack = None
            if save_heads is not None:
                data, seal = package(heads, scope, result, ref, exp, ids)
                head_pack = save_heads(key, data, seal)
                del data
            rows.append({"scope": scope, "source_support_matrix_sha256": ref["matrix_sha256"], "heads": head_pack, **result})
            print(f"{key}: {result['status']} ({result['wall_seconds']:.1f}s)", file=sys.stderr, flush=True)
            del bank, heads
    return {"schema": SCHEMA, "status": "complete" if all(r["status"] == "completed" for r in rows) else "partial",
            "source_code_sha256": ids, "runtime": {"isolated": bool(sys.flags.isolated), "no_bytecode": sys.dont_write_bytecode,
                "python": sys.version.split()[0], "numpy": np.__version__, "blas": libraries, "CUDA_VISIBLE_DEVICES": ""},
            "protocol": protocol(ops), "query_or_checkpoint_accessed": False, "raw_point_data_exported": False, "rows": rows}


def load_modules(parts):
    ops, reader, exp = [module(name, code) for name, code in zip(("_site_e5_ops", "_site_e5_reader", "_site_e5_export"), parts)]
    require(sha(parts[0]) == exp.ELASTIC_SHA, "previous split/aggregation implementation changed")
    return ops, reader, exp


def refs_for(keys, here, exp, reader):
    ref = exp.references(here, reader)
    return {k: {**{name: ref[k][name] for name in ("scope", "rows", "matrix_sha256")},
                "holdout": ref[k]["e5"]["holdout"]} for k in keys}


def remote_run(parts, refs, scratch, ids):
    ops, reader, exp = load_modules(parts)
    root = scratch_path(scratch) if scratch else None
    _, load_hop = ops.hop3d_entries(reader, "all")
    return collect(refs, refs, ops, reader, exp, ids, lambda k: load_hop(k.removeprefix("hop3d_")),
                   None if root is None else lambda key, data, seal: publish(root, key, data, seal))


def main():
    cpu_guard()
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    for name in OUTPUTS:
        group.add_argument(f"--{name}", action="store_true")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--heads-scratch")
    output.add_argument("--new-heads-scratch", action="store_true")
    p.add_argument("--history", type=Path, default=here.parents[2] / "\u5de5\u4f5c\u4e8c_TTA" / "\u5b9e\u9a8c\u8bb0\u5f55")
    args = p.parse_args()
    trial = next(name for name in OUTPUTS if getattr(args, name.replace("-", "_")))
    out = here / OUTPUTS[trial]
    require(not out.exists(), "refusing to replace an existing site-E5 result")
    sources = ("elastic_robust.py", "fed_baselines.py", "export_elastic_readouts.py", "site_corruption_e5.py")
    parts = tuple((here / name).read_bytes() for name in sources)
    ids = {name: sha(blob) for name, blob in zip(sources, parts)}
    ops, reader, exp = load_modules(parts[:3])
    keys = ((exp.R1,) if trial == "dual-r1" else tuple(k for k in exp.SCOPES if
            k.startswith("hop3d_") if trial == "hop3d")) if trial != "dual-rest" else tuple(
                k for k in exp.SCOPES if k.startswith("dualteacher_") and k != exp.R1)
    refs = refs_for(keys, here, exp, reader)
    scratch = args.heads_scratch
    if args.new_heads_scratch:
        scratch = exp.ssh(["mktemp", "-d", BASE + "XXXXXXXX"]).decode("ascii").strip()
    if scratch is not None:
        require(scratch_name(scratch), "invalid site-E5 scratch path")
        print("heads_scratch=" + scratch, flush=True)
    if trial == "hop3d":
        code = (inject_source(parts[3]) + f"import json\nprint(json.dumps(m.remote_run({parts[:3]!r},{refs!r},{scratch!r},{ids!r}),allow_nan=False))\n").encode("ascii")
        raw = exp.ssh(exp.remote_python("-"), code)
        require(len(raw) <= 16 * 1024**2, "oversize evidence")
        result = json.loads(raw)
        require(result["source_code_sha256"] == ids, "remote source binding mismatch")
    else:
        def load_dual(key):
            if key == exp.R1:
                return ops.load_sealed_regis1(args.history)
            data, meta, _ = reader.dual_teacher_snapshot(args.history.resolve(strict=True), int(key[-1]))
            return ops.SupportBank(data["features"], data["labels"], data["rooms"], data["source_prob"],
                                   meta["registration"], meta["shot"], meta["whitelist_sha256"], ops.SC200_NAMES), meta

        result = collect(keys, refs, ops, reader, exp, ids, load_dual,
                         None if scratch is None else lambda key, data, seal: upload(exp, parts[3], scratch, key, data, seal))
    require([row["scope"]["scope"] for row in result["rows"]] == list(keys), "result registration axis differs")
    with out.open("xb") as stream:
        stream.write(jbytes(result))
    print(out.name, result["status"], sha(out.read_bytes()), flush=True)


if __name__ == "__main__":
    main()
