"""Export sealed E3/E5 coefficient-only packs without modifying the source experiments.

Quick: python -I -B export_elastic_readouts.py --scope dualteacher_sc200_k5_r1
Batch: python -I -B export_elastic_readouts.py --all --scratch <printed remote scratch>
The DualTeacher fits run on this machine, HOP3D fits run next to the authorized
banks on A800. Only coefficient archives and aggregate JSON are published.
"""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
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

SCHEMA = "hcis_fedfold_extra_readouts_v1"
D, E3_PCTS, E5_PCTS = 256, (10, 20, 40), (10, 20, 30, 40)
METHODS = ("raw_sgca", "median_psd", "trimmed_psd", "loso_gate")
MODES = ("semantic_near", "uniform_label")
ROOT = "/chencen005/users/duqifei"
SCRATCH_PREFIX = ROOT + "/hcis_fedfold_full_elastic_readouts_20261130_"
R1 = "dualteacher_sc200_k5_r1"
SCOPES = tuple(f"{family}_{ds}_k5_r{i}" for family, ds in
               (("dualteacher", "sc200"), ("hop3d", "sc200"), ("hop3d", "scpp")) for i in range(1, 6))
MATRICES = {
    "e35_dual_sc200_k5_r1_mtx.json": "7b82a6aff02b17f2166f00fb8bf1efd87df5a9f77f67ddf343f3906a2b2e2146",
    "e35_dual_sc200_k5_r2r5_mtx.json": "13c5e92a0bfb2f9472ef67d46f567f3ded6d4e58e5387d58edc7eaa26d3bb511",
    "e35_hop3d_k5_mtx.json": "21f69dd98bb95c873c257839b1b596726169944e2a6fea01acc3a03560f2dd0e",
}
ELASTIC_SHA = "9e3907e15d52c5ac7d4613b6d6ead5cd297a7949cb7973819802fdcf7dd0e38a"
VARS = ("W", "bias", "class_valid", "temperature", "alpha")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def doc_bytes(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024**2), b""):
            h.update(part)
    return h.hexdigest()


def module(name, source):
    m = ModuleType(name)
    m.__file__ = name + ".py"
    sys.modules[name] = m
    exec(compile(source, m.__file__, "exec"), m.__dict__)
    return m


def cpu_guard():
    require(sys.flags.isolated and sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and all(os.environ.get(k) == "1" for k in THREAD_VARS), "require -I -B, no CUDA, one thread")


def fit_ref(obj):
    return {k: obj[k] for k in ("trace_g", "lambda_actual", "W_sha256_fp64_le")}


def e3_events(evidence):
    batches = evidence["coverage_seed_one_to_ten_batches"]
    require([v["number_of_batches"] for v in batches] == list(range(1, 11)), "incorrect E3 batch axis")
    for v in batches:
        require(not v["empty_batch"], "empty batch was not requested")
        yield f"e3__batch_{v['number_of_batches']:02d}", v
    moves = evidence["percentage_transitions"]
    require(tuple(v["target_pct_of_full_snapshot"] for v in moves) == E3_PCTS, "incorrect E3 percentage axis")
    for pct, v in zip(E3_PCTS, moves):
        require(v["coverage_shortfall_rooms"] == 0, "requested E3 room count is unavailable")
        for phase in ("withdraw", "rejoin"):
            yield f"e3__{phase}_{pct}", v[f"coverage_constrained_{phase}"]


def e5_cases(evidence):
    require(evidence["protocol"]["semantic_indices_rederived_from_names"] is True, "not the corrected E5 matrix")
    cases = evidence["conditions"]
    axis = [("clean", 0)] + [(mode, pct) for mode in MODES for pct in E5_PCTS]
    require([(c["attack"], c["target_pct_of_training_rows"]) for c in cases] == axis, "incorrect E5 attack axis")
    for (mode, pct), case in zip(axis, cases):
        require(case["status"] == "completed" and case["requested_flips"] == case["realized_flips"]
                and case["lost_original_class_room_pairs"] == 0, "incomplete E5 condition")
        name = "clean" if not pct else f"{mode}__p{pct}"
        yield name, case


def e3_ref(evidence):
    out = {}
    for name, event in e3_events(evidence):
        c = event["coverage"]
        require(event["status"] == "fit" and not c["below_required_room_count_classes"], "uncovered E3 head")
        out[name] = {"fit": fit_ref(event["fit"]), "rooms": c["active_rooms"], "rows": c["active_rows"], "R_c": c["R_c"]}
    return out


def e5_ref(evidence):
    holdout = {k: v for k, v in evidence["holdout"].items() if k != "frozen_source_baseline"}
    require(holdout["overlap_rooms"] == 0 and holdout["held_out_not_used_in_fit_gate_or_calibration"] is True,
            "E5 holdout is not independent of fitting")
    cases = {}
    for name, c in e5_cases(evidence):
        row = {k: c[k] for k in ("requested_flips", "realized_flips", "observed_R_c", "gated_rooms", "common_fusion_temperature")}
        row["arms"] = {m: {"fit": fit_ref(c["arms"][m]["fit"]),
                           "holdout": c["arms"][m]["held_out_ridge_only"],
                           "head_key": c["arms"][m]["readout_key"]} for m in METHODS}
        cases[name] = row
    return {"holdout": holdout, "alpha": evidence["protocol"]["fusion_alpha"],
            "native_classes": evidence["protocol"]["native_class_names"], "cases": cases}


def scope_info(scope, ident, reader, k):
    if scope == R1:
        require(ident["allowlisted_original_support_rows_verified"] is True
                and ident["checkpoint_sha256_from_prior_probe"] == reader.ARCHIVE["checkpoint"], "regis1 authority mismatch")
        encoder = ident["checkpoint_sha256_from_prior_probe"]
        state = reader.ARCHIVE["state"]
        support = ident["source_cache_seal_sha256"]
    else:
        require(ident["row_alignment_and_whitelist_verified"] is True and ident["role"] == "train_support"
                and ident["class_order"] == "base_first_native_local_indices", "native support authority mismatch")
        encoder, state, support = (ident[x] for x in ("encoder_sha256", "model_state_sha256", "seal_sha256"))
    nreg = int(scope.rsplit("r", 1)[1])
    dataset = "ScanNet200" if "_sc200_" in scope else "ScanNet++"
    require((ident["dataset"], ident["shot"], ident["registration"], k) ==
            (dataset, 5, nreg, 57 if dataset == "ScanNet200" else 30), "incorrect registration scope")
    require(all(re.fullmatch("[0-9a-f]{64}", s) for s in (encoder, state, support)), "invalid identity digest")
    return {"scope": scope, "dataset": dataset, "shot": 5, "registration": nreg, "local_classes": k,
            "native_base_classes": 12, "source_model": reader.DUAL_SOURCE if scope.startswith("dualteacher_") else reader.HOP_SOURCE,
            "encoder_sha256": encoder, "model_state_sha256": state, "support_seal_sha256": support,
            "class_order": "frozen checkpoint native local indices [0,K)", "support_only": True, "query_accessed": False}


def references(here, reader):
    result = {}
    for name, expected in MATRICES.items():
        blob = (here / name).read_bytes()
        require(sha(blob) == expected, "source E3/E5 matrix digest changed")
        doc = json.loads(blob)
        require(doc["schema"] == "HCIS_FedFold3D_E35_cpu_matrix_v2" and doc["status"] == "complete", "wrong matrix")
        family = "hop3d" if "hop3d" in name else "dualteacher"
        for r in doc["rows"]:
            policy = f"{family}_{r['key']}"
            require(policy not in result and r["status"] == "complete", "duplicate or incomplete registration")
            result[policy] = {"scope": scope_info(policy, r["authorization"], reader, r["native_classes"]),
                              "rows": r["n"], "matrix_sha256": expected,
                              "e3": e3_ref(r["E3"]), "e5": e5_ref(r["E5"])}
    require(set(result) == set(SCOPES), "expected exactly 15 finished registrations")
    return result


def f64(a):
    return np.ascontiguousarray(a, dtype="<f8")


def head_sha(w, b, mask, t, a):
    payload = (struct.pack("<4sHHdd", b"E35H", *w.shape, t, a) + np.packbits(mask, bitorder="little").tobytes()
               + f64(w).tobytes() + f64(b).tobytes())
    return sha(payload)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12)


def fit_check(old, new):
    require(all(close(old[k], new[k]) for k in ("trace_g", "lambda_actual")), "replayed normal equations changed")
    return old["W_sha256_fp64_le"] == new["W_sha256_fp64_le"]


def pack(bank, ident, ref, elastic, reader, code_ids):
    cpu_guard()
    scope = scope_info(ref["scope"]["scope"], ident, reader, bank.k)
    require(scope == ref["scope"] and len(bank.labels) == ref["rows"], "not the original authorized support bank")
    captured = {}
    original = elastic.e3_trial

    def retain(*args, **kwargs):
        solution, event = original(*args, **kwargs)
        if solution is not None:
            captured[event["fit"]["W_sha256_fp64_le"]] = solution.W
        return solution, event

    with elastic.cpu_blas() as libs:
        elastic.e3_trial = retain
        try:
            e3 = elastic.run_e3(bank)
        finally:
            elastic.e3_trial = original
        e5, e5_heads = elastic.run_e5(bank)
    require(e3["status"] == e5["status"] == "completed", "source experiment did not complete")
    live3, live5 = e3_ref(e3), e5_ref(e5)
    old3, old5 = ref["e3"], ref["e5"]
    require(tuple(old3) == tuple(live3) and tuple(old5["cases"]) == tuple(live5["cases"])
            and all(old5[k] == live5[k] for k in ("holdout", "alpha", "native_classes")), "archive holdout or arm axis changed")
    items = []
    for key in live3:
        old, new = old3[key], live3[key]
        require(all(old[k] == new[k] for k in ("rooms", "rows", "R_c")), "E3 membership changed")
        items.append((key, captured[new["fit"]["W_sha256_fp64_le"]], 1.0, 1.0, old["fit"], new["fit"], min(new["R_c"])))
    for case, new in live5["cases"].items():
        old = old5["cases"][case]
        require(all(old[k] == new[k] for k in ("requested_flips", "realized_flips", "observed_R_c", "gated_rooms"))
                and close(old["common_fusion_temperature"], new["common_fusion_temperature"]), "E5 attack/gate/calibration changed")
        for m in METHODS:
            a0, a1 = old["arms"][m], new["arms"][m]
            require(a0["head_key"] == a1["head_key"] and a0["holdout"] == a1["holdout"], "E5 holdout replay changed")
            head = e5_heads.heads[a1["head_key"]]
            require(head.alpha == old5["alpha"] and close(head.temperature, old["common_fusion_temperature"]),
                    "refit changed the fusion recipe")
            items.append((f"e5__{case}__{m}", head.W, old["common_fusion_temperature"], head.alpha,
                          a0["fit"], a1["fit"], min(new["observed_R_c"])))
    names = [x[0] for x in items]
    require(len(names) == len(set(names)) == 52, "expected exactly 16 E3 and 36 E5 heads")
    w = f64(np.stack([x[1] for x in items]))
    bias = np.zeros((len(names), bank.k), dtype="<f8")
    valid = np.ones(bias.shape, dtype=bool)
    temperatures, alphas = f64([x[2] for x in items]), f64([x[3] for x in items])
    scope.update(branches=names, source_matrix_sha256=ref["matrix_sha256"],
                 e3_fit_scope="same authorized snapshot; coverage-constrained batch or membership subset; pure readout",
                 e5_fit_scope="only original training-support room partition; no held-out or query fitting")
    head_records = []
    for i, (name, _, t, a, old, actual, min_rc) in enumerate(items):
        require(min_rc >= 2 and sha(w[i].tobytes()) == actual["W_sha256_fp64_le"], "invalid head weight/coverage")
        bitwise = fit_check(old, actual)
        head_records.append({"name": name, "sha256": head_sha(w[i], bias[i], valid[i], t, a),
                             "W_sha256_fp64_le": actual["W_sha256_fp64_le"],
                             "matrix_W_sha256_fp64_le": old["W_sha256_fp64_le"], "matches_matrix_W_sha256": bitwise,
                             "temperature": t, "alpha": a, "min_training_rooms_per_class": min_rc})
    stream = io.BytesIO()
    np.savez_compressed(stream, schema=np.array(SCHEMA), metadata=np.array(doc_bytes(scope).decode("ascii").strip()),
                        name=np.array(names), W=w, bias=bias, class_valid=valid, temperature=temperatures, alpha=alphas)
    data = stream.getvalue()
    seal = {"schema": SCHEMA + "_seal", "status": "complete", "scope": scope, "npz_sha256": sha(data),
            "npz_bytes": len(data), "shape": list(w.shape), "heads": head_records,
            "bitwise_matched_heads": sum(x["matches_matrix_W_sha256"] for x in head_records),
            "archived_coverage_ridge_and_e5_holdout_match": True, "source_code_sha256": code_ids,
            "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "blas": libs, "cuda_visible_devices": ""},
            "raw_support_arrays_or_labels_persisted": False, "query_accessed": False}
    validate_pack(data, seal)
    return data, seal


def validate_pack(data, seal):
    require(sha(data) == seal["npz_sha256"] and len(data) == seal["npz_bytes"], "wrong archive bytes")
    with np.load(io.BytesIO(data), allow_pickle=False, max_header_size=4096) as z:
        require(set(z.files) == {"schema", "metadata", "name", *VARS} and z["schema"].item() == SCHEMA, "wrong archive schema")
        scope, names = json.loads(z["metadata"].item()), z["name"].tolist()
        vertices = tuple(z[k] for k in VARS)
    w, b, mask, t, a = vertices
    k = scope["local_classes"]
    require(scope == seal["scope"] and names == scope["branches"] == [r["name"] for r in seal["heads"]]
            and len(names) == len(set(names)) == 52 and list(w.shape) == seal["shape"] == [52, D, k]
            and b.shape == mask.shape == (52, k) and t.shape == a.shape == (52,)
            and all(v.dtype == np.dtype("<f8") and np.isfinite(v).all() for v in (w, b, t, a))
            and mask.dtype == np.dtype(bool) and mask.all() and not b.any()
            and (t > 0).all() and ((a > 0) & (a <= 1)).all(), "invalid head arrays or scope")
    for j, rr in enumerate(seal["heads"]):
        require(head_sha(*(v[j] for v in vertices)) == rr["sha256"] and sha(w[j].tobytes()) == rr["W_sha256_fp64_le"],
                "head digest mismatch")


# The small receiver verifies the frame and publishes with exclusive creates. It
# never runs a model, opens a support bank, or copies to the old home directory.
RECEIVER = r'''
import hashlib, json, os, pathlib, re, struct, sys
root, key = pathlib.Path(sys.argv[1]), sys.argv[2]
if not (re.fullmatch(r'/chencen005/users/duqifei/hcis_fedfold_full_elastic_readouts_20261130_[A-Za-z0-9]{8}', str(root))
        and root.resolve(strict=True) == root and root.is_dir() and root.stat().st_uid == os.geteuid()
        and not root.stat().st_mode & 0o077 and re.fullmatch(r'(dualteacher|hop3d)_(sc200|scpp)_k5_r[1-5]', key)):
    raise ValueError('outside new private scratch')
size, = struct.unpack('<Q', sys.stdin.buffer.read(8))
if not 0 < size <= 128 * 1024:
    raise ValueError('invalid seal size')
meta = sys.stdin.buffer.read(size)
pack = sys.stdin.buffer.read(8 * 1024**2 + 1)
m = json.loads(meta)
if not (m['scope']['scope'] == key and m['scope']['support_only'] is True and m['scope']['query_accessed'] is False
        and len(pack) == m['npz_bytes'] and len(pack) <= 8 * 1024**2
        and hashlib.sha256(pack).hexdigest() == m['npz_sha256']):
    raise ValueError('received bytes do not match the readout seal')
out = root / key
out.mkdir(mode=0o700)
with (out / 'readouts.npz').open('xb') as f:
    f.write(pack)
if hashlib.sha256((out / 'readouts.npz').read_bytes()).hexdigest() != m['npz_sha256']:
    raise ValueError('read-back hash mismatch')
with (out / 'seal.json').open('xb') as f:
    f.write(meta)
print(json.dumps({'scope': key, 'path': str(out / 'readouts.npz'), 'npz_sha256': m['npz_sha256'],
                  'seal_sha256': hashlib.sha256(meta).hexdigest(), 'shape': m['shape'],
                  'bitwise_matched_heads': m['bitwise_matched_heads']}))
'''


def scratch_path(scratch):
    root = Path(scratch)
    require(re.fullmatch(re.escape(SCRATCH_PREFIX) + "[A-Za-z0-9]{8}", scratch)
            and root.resolve(strict=True) == root and root.is_dir()
            and root.stat().st_uid == os.geteuid() and not (root.stat().st_mode & 0o077), "not a new private scratch")
    return root


def result(root, scope, seal, reused=False):
    return {"scope": scope, "path": str(root / scope / "readouts.npz"), "npz_sha256": seal["npz_sha256"],
            "seal_sha256": file_sha(root / scope / "seal.json"), "shape": seal["shape"],
            "bitwise_matched_heads": seal["bitwise_matched_heads"], "reused": reused}


def existing(root, key, ref):
    base = root / key
    require(base.resolve(strict=True) == base, "unexpected registration directory")
    ps, pp = base / "seal.json", base / "readouts.npz"
    require(ps.is_file() and not ps.is_symlink() and pp.is_file() and not pp.is_symlink()
            and ps.stat().st_size <= 128 * 1024 and pp.stat().st_size <= 8 * 1024**2, "incomplete readout pack")
    seal = json.loads(ps.read_bytes())
    require(seal["schema"] == SCHEMA + "_seal" and seal["status"] == "complete"
            and all(seal["scope"].get(k) == v for k, v in ref["scope"].items())
            and seal["scope"]["source_matrix_sha256"] == ref["matrix_sha256"], "existing pack does not match the archived scope")
    validate_pack(pp.read_bytes(), seal)
    return result(root, key, seal, True)


def remote(scratch, action, refs, ec, rc, ids):
    cpu_guard()
    root = scratch_path(scratch)
    if action == "existing":
        return {"records": [existing(root, key, ref) for key, ref in refs.items() if (root / key).exists()]}
    if action == "verify":
        records = [existing(root, key, refs[key]) for key in SCOPES]
        aggregate = {"schema": SCHEMA + "_batch", "status": "complete", "root": scratch,
                     "support_only": True, "query_accessed": False, "scope_count": len(records),
                     "head_count": 52 * len(records), "records": records}
        data = doc_bytes(aggregate)
        final = root / "batch_seal.json"
        if final.exists():
            require(not final.is_symlink() and final.read_bytes() == data, "batch seal differs")
        else:
            with final.open("xb") as stream:
                stream.write(data)
        return {"batch_seal": str(final), "batch_seal_sha256": sha(data), "records": records}
    require(action == "fit", "unknown remote action")
    e, reader = module("_sealed_e35_ops", ec), module("_sealed_e2_support", rc)
    path = Path(e.HOP_ROOT).resolve(strict=True)
    report = reader.hop3d_report(path)
    records = []
    for key, ref in refs.items():
        require(key.startswith("hop3d_"), "remote fits are HOP3D support only")
        if (root / key).exists():
            item = existing(root, key, ref)
        else:
            native = key.removeprefix("hop3d_")
            dat, ident, _ = reader.hop3d_snapshot(path, native, report[native])
            names = e.SC200_NAMES if "_sc200_" in key else e.SCPP_NAMES
            bank = e.SupportBank(dat["features"], dat["labels"], dat["rooms"], dat["source_prob"],
                                 ident["registration"], 5, ident["support_manifest_sha256"], names)
            data, seal = pack(bank, ident, ref, e, reader, ids)
            out = root / key
            out.mkdir(mode=0o700)
            with (out / "readouts.npz").open("xb") as stream:
                stream.write(data)
            require(file_sha(out / "readouts.npz") == seal["npz_sha256"], "read-back hash mismatch")
            with (out / "seal.json").open("xb") as stream:
                stream.write(doc_bytes(seal))
            item = result(root, key, seal)
            del bank, dat, data
        records.append(item)
        print(f"{key}: published; archived W byte matches {item['bitwise_matched_heads']}/52", file=sys.stderr, flush=True)
    return {"records": records}


def ssh(args, data=None):
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o",
                             "ServerAliveInterval=15", "a800", shlex.join(args)], input=data, stdout=subprocess.PIPE,
                            check=True, timeout=900)
    return result.stdout


def remote_python(*args):
    return ["nice", "-n", "10", "env", "CUDA_VISIBLE_DEVICES=", *(k + "=1" for k in THREAD_VARS), "python", "-I", "-B", *args]


def dispatch(scratch, action, refs, exporter, ec, rc):
    ids = {"exporter": sha(exporter), "elastic_robust": sha(ec), "shared_e2_reader": sha(rc)}
    script = ("import json, types, sys, hashlib\n"
              f"code={exporter!r}\n"
              f"assert hashlib.sha256(code).hexdigest()=={ids['exporter']!r}\n"
              "e=types.ModuleType('export_elastic_readouts'); sys.modules[e.__name__]=e\n"
              "exec(compile(code,'export_elastic_readouts.py','exec'),e.__dict__)\n"
              f"print(json.dumps(e.remote({scratch!r},{action!r},{refs!r},{ec!r},{rc!r},{ids!r})))\n").encode("ascii")
    return json.loads(ssh(remote_python("-"), script))


def main():
    cpu_guard()
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scope", choices=SCOPES)
    group.add_argument("--all", action="store_true")
    group.add_argument("--hop3d", action="store_true")
    group.add_argument("--dualteacher", action="store_true")
    group.add_argument("--verify", action="store_true")
    parser.add_argument("--scratch", help="reuse the printed remote scratch; never overwrite packs")
    parser.add_argument("--history", type=Path, default=here.parents[2] / "\u5de5\u4f5c\u4e8c_TTA" / "\u5b9e\u9a8c\u8bb0\u5f55")
    ns = parser.parse_args()
    ec, rc, exporter = [(here / n).read_bytes() for n in ("elastic_robust.py", "fed_baselines.py", "export_elastic_readouts.py")]
    require(sha(ec) == ELASTIC_SHA, "archived experiment implementation changed")
    ids = {"exporter": sha(exporter), "elastic_robust": sha(ec), "shared_e2_reader": sha(rc)}
    e, reader = module("_sealed_e35_ops", ec), module("_sealed_e2_support", rc)
    ref = references(here, reader)
    scratch = ns.scratch
    if scratch is None:
        require(not ns.verify, "verification needs the scratch path")
        scratch = ssh(["mktemp", "-d", SCRATCH_PREFIX + "XXXXXXXX"]).decode("ascii").strip()
    require(re.fullmatch(re.escape(SCRATCH_PREFIX) + "[A-Za-z0-9]{8}", scratch), "invalid scratch path")
    print("scratch=" + scratch, flush=True)
    if ns.verify:
        print(json.dumps(dispatch(scratch, "verify", ref, exporter, ec, rc)), flush=True)
        return
    keys = ([ns.scope] if ns.scope else [x for x in SCOPES if ns.all or x.startswith("hop3d_" if ns.hop3d else "dualteacher_")])
    dual_keys = [k for k in keys if k.startswith("dualteacher_")]
    reused = set()
    if ns.scratch is not None and dual_keys:
        live = dispatch(scratch, "existing", {key: ref[key] for key in dual_keys}, exporter, ec, rc)
        for item in live["records"]:
            reused.add(item["scope"])
            print(json.dumps(item), flush=True)
    for scope in dual_keys:
        if scope in reused:
            continue
        if scope == R1:
            bank, ident = e.load_sealed_regis1(ns.history)
        else:
            dat, ident, _ = reader.dual_teacher_snapshot(ns.history.resolve(strict=True), int(scope[-1]))
            bank = e.SupportBank(dat["features"], dat["labels"], dat["rooms"], dat["source_prob"],
                                 ident["registration"], 5, ident["whitelist_sha256"], e.SC200_NAMES)
            del dat
        data, seal = pack(bank, ident, ref[scope], e, reader, ids)
        metadata = doc_bytes(seal)
        out = ssh(remote_python("-c", RECEIVER, scratch, scope), struct.pack("<Q", len(metadata)) + metadata + data)
        print(out.decode("ascii").strip(), flush=True)
        del bank, data
    hop = {scope: ref[scope] for scope in keys if scope.startswith("hop3d_")}
    if hop:
        print(json.dumps(dispatch(scratch, "fit", hop, exporter, ec, rc)), flush=True)
    if ns.all:
        print(json.dumps(dispatch(scratch, "verify", ref, exporter, ec, rc)), flush=True)


if __name__ == "__main__":
    main()
