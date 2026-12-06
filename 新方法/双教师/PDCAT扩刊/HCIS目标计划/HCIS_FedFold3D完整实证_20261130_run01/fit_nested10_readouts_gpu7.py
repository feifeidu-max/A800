"""CPU reader for the separately sealed SC200 r1 nested10 training support.

  python -I -B fit_nested10_readouts.py --synthetic
  python -I -B fit_nested10_readouts.py --support-dir DIR --support-seal-sha256 SHA --check-inputs-only
  python -I -B fit_nested10_readouts.py --support-dir DIR --support-seal-sha256 SHA --out NEW_DIR

The real input requires the finished support producer and a separately supplied
seal digest. Neither a query nor a P0 array is opened. Synthetic mode writes
nothing and never calls the real loader.
"""

import argparse
from dataclasses import dataclass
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
import zipfile

THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
if __name__ == "__main__":
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise SystemExit("Use python -I -B")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in THREAD_VARS:
        os.environ[var] = "1"

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

SHOTS = (1, 2, 3, 5, 10)
D, K, BASE, BASE_ROWS, SCANS = 256, 57, 12, 1536, 450
NMAX = BASE_ROWS + 16 * SCANS
TRI = np.triu_indices(D)
UPPER = len(TRI[0])
REL, TOL, HOLDOUT_SEED = 0.01, 1e-10, 30101130
BANK = ("scene", "point_id", "coord", "feat", "label", "room", "class_rank", "source_line")
INDEX = ("shots", "prefix_end", "physical_rooms", "class_room_rows", "class_scan_counts")
SUPPORT_FILES = {"bank.npz", "prefix_index.npz", "plan.json", "support_manifest.json", "runtime.json"}
PRODUCER_SHA = "c9f9baf46cb7e09c08840ba1046d39d384aaca1add27f40a2e9c02bad94e1f36"
AUDIT_CODE_SHA = "a353fe6af01ea0f77ac2dddcb3a76ab14c0025b6ccdd3f32374686a3648f667d"
AUDIT_JSON_SHA = "81c0475ef6441964e08a9e2f9c2ec729f7a431eba729b49a303c73d85de0d12b"
HEAD_SCHEMA = "hcis_nested10_sc200_raw_readouts_v1"
REPORT_SCHEMA = "hcis_nested10_sc200_cpu_fit_v1"
HEAD_NAMES = tuple(f"e3__nested10_prefix_{p:02d}" for p in SHOTS)
DIGEST = re.compile(r"[0-9a-f]{64}")
SCENE = re.compile(r"scene[0-9]{4}_[0-9]{2}")
HEADER = struct.Struct("<4sIII")  # verb, opaque room or broadcast code, stage, body byte length
BLOCK = struct.Struct("<HI")  # class ordinal, added sample count


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, indent=2, allow_nan=False).encode("ascii") + b"\n"


def file_bytes(path, expected, cap):
    require(isinstance(expected, str) and DIGEST.fullmatch(expected), "expected SHA-256")
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), "unsafe or absent sealed input")
    with path.open("rb") as f:
        data = f.read(cap + 1)
    require(0 < len(data) <= cap and sha(data) == expected, f"sealed digest or byte limit: {path.name}")
    return data


def read_json(path, expected):
    return json.loads(file_bytes(path, expected, 8 * 1024**2))


def pinned_module(root, filename, expected):
    code = file_bytes(root / filename, expected, 512 * 1024)
    mod = ModuleType("_nested10_bound_" + Path(filename).stem)
    mod.__file__ = str(root / filename)
    sys.modules[mod.__name__] = mod
    exec(compile(code, mod.__file__, "exec"), mod.__dict__)
    return mod


def refs(assets):
    return (pinned_module(assets, "support_nested10_sc200_gpu7.py", PRODUCER_SHA),
            pinned_module(assets, "audit_e3_registrations.py", AUDIT_CODE_SHA))


def load_npz(blob, expected):
    """Inspect archive headers before allocation; expected maps name to shape/dtype."""
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        members = archive.infolist()
        require(len(members) == len(expected) and set(archive.namelist()) == {k + ".npy" for k in expected}
                and sum(v.file_size for v in members) <= 64 * 1024**2, "unexpected or unbounded NPZ schema")
        for field, (shape, dtype) in expected.items():
            member = archive.getinfo(field + ".npy")
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                header = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                require(header is not None, "unsupported NPY header")
                arr_shape, fortran, dt = header(stream, max_header_size=4096)
                require(not fortran and not dt.hasobject and len(arr_shape) == len(shape)
                        and all(a == e if e is not None else 0 < a <= NMAX for a, e in zip(arr_shape, shape))
                        and (dt == np.dtype(dtype) if dtype != "unicode" else dt.kind == "U" and 0 < dt.itemsize <= 64)
                        and stream.tell() + math.prod(arr_shape) * dt.itemsize == member.file_size,
                        f"wrong shape, dtype or length: {field}")
    with np.load(io.BytesIO(blob), allow_pickle=False, max_header_size=4096) as archive:
        return {k: archive[k] for k in expected}


def bank_layout(n):
    return {"scene": ((n,), "unicode"), "point_id": ((n,), "<i8"), "coord": ((n, 3), "<f4"),
            "feat": ((n, D), "<f4"), "label": ((n,), "<i8"), "room": ((n,), "unicode"),
            "class_rank": ((n,), "<i2"), "source_line": ((n,), "<i2")}


def index_layout():
    return {"shots": ((5,), "<i2"), "prefix_end": ((5,), "<i8"), "physical_rooms": ((None,), "unicode"),
            "class_room_rows": ((5, K, None), "<i4"), "class_scan_counts": ((5, K), "<i4")}


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes(order="C") == b.tobytes(order="C")


def base_fingerprint(bank):
    keys = BANK[:6]
    out = {}
    for field in keys:
        a = bank[field][:BASE_ROWS]
        out[field] = sha(canon([a.dtype.str, list(a.shape)]) + b"\0" + a.tobytes(order="C"))
    return sha(canon(out))


def validate(bank, index, entries, records, base, producer):
    n = len(bank["label"])
    require(BASE_ROWS + SCANS <= n <= NMAX and set(bank) == set(BANK) and set(index) == set(INDEX), "wrong support arrays")
    for field, (shape, dtype) in bank_layout(n).items():
        a = bank[field]
        require(a.shape == shape and (a.dtype.kind == "U" if dtype == "unicode" else a.dtype == np.dtype(dtype)), "unsupported bank shape/type")
    x, y, ids = bank["feat"], bank["label"], bank["point_id"]
    scenes = bank["scene"].tolist()
    require(np.isfinite(x).all() and np.all(np.any(x != 0, axis=1)) and np.isfinite(bank["coord"]).all()
            and np.all((0 <= y) & (y < K)) and np.all(ids >= 0)
            and all(SCENE.fullmatch(s) for s in scenes) and np.array_equal(bank["room"], [s[:9] for s in scenes]),
            "invalid feature, label, raw row or physical room")
    for f in BANK[:6]:
        # Concatenation may widen the Unicode dtype. Match the original storage
        # after a lossless round trip, then compare the selected bytes.
        a, b = bank[f][:BASE_ROWS], base[f]
        if a.dtype.kind == "U":
            cast = a.astype(b.dtype)
            require(np.array_equal(a, cast.astype(a.dtype)), "truncated base IDs")
            a = cast
        require(same(a, b), f"fixed archive base rows changed: {f}")
    require(len(np.unique(bank["room"][:BASE_ROWS])) == producer.BASE_ROOMS
            and np.array_equal(np.bincount(y[:BASE_ROWS], minlength=K), np.r_[np.full(BASE, 128), np.zeros(K-BASE)])
            and all(np.unique(bank["room"][:BASE_ROWS][y[:BASE_ROWS] == c]).size == 2 for c in range(BASE)),
            "base class budget or room support changed")
    recalculated, stages = producer.prefix_index(bank, entries)
    require(all(same(index[f], recalculated[f]) for f in INDEX), "producer prefix index fails independent row reconstruction")
    order = sorted(entries, key=lambda e: (e.class_rank, e.source_line))
    require(len(order) == len(records) == SCANS, "wrong novel scan inventory")
    first = BASE_ROWS
    for row, e in zip(records, order):
        scene = e.train_relative_item.removeprefix("train/")
        n_selected, authorized, raw = (row[k] for k in ("selected_points", "authorized_points", "raw_points"))
        require(tuple(row[k] for k in ("scene", "room", "label", "raw_class", "rank", "source_line")) ==
                (scene, e.naming_derived_room, e.native_class, e.raw_class, e.class_rank, e.source_line)
                and row["original_mapping"] == "identity"
                and all(type(v) is int for v in (n_selected, authorized, raw))
                and 1 <= n_selected <= min(16, authorized) <= raw and authorized <= raw,
                "novel record is outside the audited train class/scan assignment")
        last = first + n_selected
        sl = slice(first, last)
        require(last <= n and np.all(bank["scene"][sl] == scene) and np.all(y[sl] == e.native_class)
                and np.all(bank["source_line"][sl] == e.source_line) and np.all(bank["class_rank"][sl] == e.class_rank)
                and np.all(ids[sl] < raw) and np.all(np.diff(ids[sl]) > 0), "novel rows do not follow their sealed scan and ascending original indices")
        first = last
    require(first == n, "unaccounted support rows")
    return stages, base_fingerprint(bank)


def fixed_base(path, p, prov):
    original = read_json(path / "seal.json", p.BASE_SEAL_SHA)
    inputs, files = original["inputs"], original["files"]
    require(original["status"] == "complete" and original["stage"] == "support"
            and (inputs["checkpoint_sha256"], inputs["config_sha256"], original["extra"]["model_state_sha256"]) ==
                (p.CKPT_SHA, p.RECIPE_SHA, p.STATE_SHA) and prov["seal_sha256"] == p.BASE_SEAL_SHA
            and (prov["bank_sha256"], prov["source_plan_sha256"], prov["manifest_sha256"]) ==
                (files["bank.npz"], files["plan.json"], files["support_manifest.json"])
            and prov["rows"] == BASE_ROWS and prov["physical_rooms"] == p.BASE_ROOMS
            and prov["train_label_payload_reopened_for_base"] is False, "base archive provenance mismatch")
    ident = read_json(path / "identity.json", files["identity.json"])
    require(ident == dict(inputs=inputs, model_state_sha256=p.STATE_SHA, seed=p.SEED), "base identity mismatch")
    plan = read_json(path / "plan.json", files["plan.json"])
    manifest = read_json(path / "support_manifest.json", files["support_manifest.json"])
    spans = p.base_spans(plan, manifest)
    require(sha(canon(spans)) == prov["archive_base_spans_sha256"], "base whitelist slice changed")
    # Pinned slice_base decodes only the six base columns and only the authorized base spans, never p0.
    return p.slice_base(file_bytes(path / "bank.npz", files["bank.npz"], 32 * 1024**2), spans)


def load_training_support(root, expected_seal, assets, base_dir, producer, audit):
    seal = read_json(root / "seal.json", expected_seal)
    inp, ext, files = seal["inputs"], seal["extra"], seal["files"]
    require((seal["schema_version"], seal["status"], seal["stage"], seal["key"], seal["seed"]) ==
            (1, "complete", "support", producer.KEY, producer.SEED) and set(files) == SUPPORT_FILES,
            "not a complete nested10 producer seal")
    require((inp["dataset"], inp["registration"], inp["source_model_trained_shot"], inp["nested_novel_shots"]) ==
            ("sc200", 1, 5, list(SHOTS))
            and (inp["table_sha256"], inp["registration_audit_sha256"], inp["checkpoint_sha256"], inp["model_state_sha256"],
                 inp["config_sha256"], inp["geometry_recipe_config_sha256"], inp["ledger_sha256"],
                 inp["patch_helper_sha256"], inp["worker_sha256"], inp["stage_code_sha256"]) ==
            (producer.TABLE_SHA, AUDIT_JSON_SHA, producer.CKPT_SHA, producer.STATE_SHA,
             producer.CONFIG_SHA, producer.RECIPE_SHA, producer.LEDGER_SHA, producer.PATCH_SHA, PRODUCER_SHA, producer.PINS),
            "unexpected frozen model, source whitelist, recipe or producer identity")
    require((ext["feature_dim"], ext["class_order"], ext["num_base"], ext["num_classes"], ext["novel_scene_passes"],
             ext["base_scene_passes"], ext["training_updates"]) == (D, "base_first", BASE, K, SCANS, 0, 0)
            and all(ext[k] is False for k in ("source_head_used", "query_data_read", "query_gt_read"))
            and all(ext[k] is True for k in ("original_row_id", "prefixes_share_one_feature_array", "shots_are_scan_counts_not_physical_room_counts")),
            "producer boundary/axes changed")
    plan = read_json(root / "plan.json", files["plan.json"])
    manifest = read_json(root / "support_manifest.json", files["support_manifest.json"])
    runtime = read_json(root / "runtime.json", files["runtime.json"])
    require(runtime["worker_sha256"] == PRODUCER_SHA, "runtime does not bind the pinned producer")
    report = read_json(assets / "e3_registration_audit.json", AUDIT_JSON_SHA)
    approved = report["datasets"]["sc200"][0]["proposed_prefixes"]
    entries = tuple(audit.Entry(*row) for row in plan["ordered_10shot_allocation"])
    require(report["schema"] == audit.SCHEMA and report["audit_script_sha256"] == AUDIT_CODE_SHA and approved["registration"] == 1
            and approved["source_10shot"]["sha256"] == producer.TABLE_SHA
            and plan["audited_prefix_plan"] == approved == audit.ordered_prefix_plan("sc200", 1, entries, approved["source_10shot"])
            and len(entries) == len({e.train_relative_item for e in entries}) == SCANS
            and plan["base"] == inp["base"] and tuple(plan["native_to_raw_label_ids"]) == audit.DATASETS["sc200"][3]
            and len(plan["class_names"]) == len(set(plan["class_names"])) == K
            and plan["novel_sampling"] == {"patches_per_scan": 1, "radius_m": 0.5, "max_points_per_patch": 16}
            and manifest["query_data_read"] is False and manifest["query_gt_read"] is False,
            "embedded allocation or whitelist does not reproduce the immutable audit")
    rows = ext["rows"]
    require(type(rows) is int and BASE_ROWS + SCANS <= rows <= NMAX, "invalid producer row budget")
    bank = load_npz(file_bytes(root / "bank.npz", files["bank.npz"], 32 * 1024**2), bank_layout(rows))
    index = load_npz(file_bytes(root / "prefix_index.npz", files["prefix_index.npz"], 16 * 1024**2), index_layout())
    base = fixed_base(base_dir, producer, inp["base"])
    stages, base_hash = validate(bank, index, entries, manifest["scenes"], base, producer)
    require(stages == manifest["stages"], "producer stage summary changed")
    identity = {"key": producer.KEY, "dataset": "ScanNet200", "registration": 1, "source_model_trained_shot": 5,
                "encoder_sha256": producer.CKPT_SHA, "model_state_sha256": producer.STATE_SHA,
                "table_sha256": producer.TABLE_SHA, "support_seal_sha256": expected_seal,
                "plan_sha256": files["plan.json"], "manifest_sha256": files["support_manifest.json"],
                "bank_sha256": files["bank.npz"], "prefix_index_sha256": files["prefix_index.npz"],
                "base_archive_seal_sha256": producer.BASE_SEAL_SHA, "base_bytes_sha256": base_hash,
                "base_rows_identical_to_pinned_archive_and_all_five_prefixes": BASE_ROWS,
                "rows": rows, "class_order": "native base-first indices", "class_names": plan["class_names"],
                "support_only": True, "query_accessed": False, "source_probability_present_in_nested_bank": False}
    return bank, index, identity, stages


@dataclass(frozen=True)
class Moment:
    n: int
    gram: np.ndarray
    first: np.ndarray


def blocks_from_rows(x, y, room):
    pairs = np.column_stack((y, room))
    pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
    return {(int(c), int(r)): Moment(len(v), (v.T @ v)[TRI], v.sum(axis=0))
            for i, (c, r) in enumerate(pairs) for v in (x[inverse == i],)}


class State:
    def __init__(self):
        self.blocks = {}
        self.rc = np.zeros(K, dtype=np.int64)
        self.g = np.zeros((K, UPPER), dtype=np.float64)
        self.h = np.zeros((K, D), dtype=np.float64)

    def clone(self):
        result = State()
        result.blocks = self.blocks.copy()
        result.rc[:] = self.rc
        result.g[:] = self.g
        result.h[:] = self.h
        return result

    def put(self, key, new):
        c, _ = key
        old = self.blocks.pop(key, None)
        if old is not None:
            self.rc[c] -= 1
            self.g[c] -= old.gram / old.n
            self.h[c] -= old.first / old.n
        if new is not None:
            self.blocks[key] = new
            self.rc[c] += 1
            self.g[c] += new.gram / new.n
            self.h[c] += new.first / new.n
        if self.rc[c] == 0:
            self.g[c].fill(0)
            self.h[c].fill(0)

    def append(self, deltas):
        merged = 0
        for key, add in deltas.items():
            old = self.blocks.get(key)
            if old is not None:
                add = Moment(old.n + add.n, old.gram + add.gram, old.first + add.first)
                merged += 1
            self.put(key, add)
        return merged

    def stats(self):
        require(np.all(self.rc > 0), "full-class readout unavailable after room removal")
        weights = 1.0 / (K * self.rc)
        buf = weights @ self.g
        g = np.empty((D, D), dtype=np.float64)
        g[TRI] = buf
        g[(TRI[1], TRI[0])] = buf
        return g, (weights[:, None] * self.h).T


def central(x, label, rooms, n_rooms):
    counts = np.zeros((K, n_rooms), dtype=np.int64)
    np.add.at(counts, (label, rooms), 1)
    rc = (counts > 0).sum(axis=1)
    require(np.all(rc > 0), "central reference has a missing class")
    a = 1.0 / (K * rc[label] * counts[label, rooms])
    mass_error = np.max(np.abs(np.bincount(label, weights=a, minlength=K) - 1 / K))
    require(abs(float(a.sum()) - 1) <= 1e-12 and mass_error <= 1e-12, "incorrect class/room normalization")
    weighted = x * a[:, None]
    return (x.T @ weighted, weighted.T @ np.eye(K)[label]), rc, float(a.sum())


def solve(stats):
    g, h = stats
    trace = float(np.trace(g))
    lam = REL * trace / D
    require(np.isfinite(g).all() and np.isfinite(h).all() and math.isfinite(lam) and lam > 0, "invalid normal equations")
    system = g.copy()
    system.flat[::D+1] += lam
    w = np.linalg.solve(system, h)
    residual = float(np.linalg.norm(system @ w - h) / max(float(np.linalg.norm(h)), 1e-30))
    require(np.isfinite(w).all() and residual <= 1e-8, "invalid FP64 ridge solution")
    return w, {"trace_G": trace, "lambda": lam, "solve_relative_residual": residual,
               "W_sha256_fp64_le": sha(np.ascontiguousarray(w, dtype="<f8").tobytes())}


def relative(ref, value):
    error = float(np.linalg.norm(value - ref) / max(float(np.linalg.norm(ref)), 1e-30))
    require(error <= TOL, f"FP64 central parity exceeds {TOL}: {error}")
    return error


def parity(state, x, y, r, nrooms):
    ref, rc, mass = central(x, y, r, nrooms)
    require(np.array_equal(rc, state.rc), "incremental R_c differs from central count")
    local = state.stats()
    w, fit = solve(local)
    target, _ = solve(ref)
    return w, {**fit, "row_weight_mass": mass,
               "central_relative_fro": {k: relative(a, b) for k, a, b in zip(("G", "H", "W"), (*ref, target), (*local, w))}}


def wire_math(blocks, active, removed_rooms=0):
    senders = len({r for _, r in blocks})
    up_delta = senders * (HEADER.size + struct.calcsize("<H")) + len(blocks) * (BLOCK.size + 8 * (UPPER + D))
    drops = removed_rooms * HEADER.size
    acks = (senders + removed_rooms) * HEADER.size
    coverage = HEADER.size + K * 4  # uint32 R_c per native class
    head = HEADER.size + 8 * (1 + D * K)  # trace ridge and pure W
    return {"statistics_class_room_blocks": len(blocks), "statistics_sending_rooms": senders,
            "delta_statistics_uplink": up_delta, "withdraw_uplink": drops, "acks_downlink": acks,
            "R_c_broadcast": coverage, "pure_W_and_ridge_broadcast": head, "pure_W_payload": D*K*8,
            "total_logical_broadcast": up_delta + drops + acks + coverage + head,
            "total_unicast_to_each_active_room": up_delta + drops + acks + active * (coverage + head)}


def choose_holdout(y, r, n_rooms):
    """Choose once on the smallest prefix; no label or room is silently dropped in refits."""
    counts = np.zeros((K, n_rooms), dtype=np.int64)
    np.add.at(counts, (y, r), 1)
    present = counts > 0
    rc = present.sum(axis=1)
    requested = math.ceil(0.20 * len(y))
    rooms, points = [], 0
    for i in np.random.default_rng(HOLDOUT_SEED).permutation(np.flatnonzero(np.any(present, axis=0))):
        candidate = rc - present[:, i]
        if np.all(candidate >= 1):
            rooms.append(int(i))
            points += int(counts[:, i].sum())
            rc = candidate
            if points >= requested:
                break
    return rooms, requested


def diagnostic(scores, y):
    offset = scores - scores.max(axis=1, keepdims=True)
    nll = np.log(np.exp(offset).sum(axis=1)) - offset[np.arange(len(y)), y]
    good = scores.argmax(axis=1) == y
    return {"rows": len(y), "present_classes": int(np.unique(y).size), "top1": float(good.mean()),
            "macro_top1_present_classes_only": float(np.mean([good[y == c].mean() for c in np.unique(y)])),
            "NLL_fixed_temperature_1": float(nll.mean())}


def fit_prefixes(bank, index):
    x = np.ascontiguousarray(bank["feat"], dtype=np.float64)
    y = bank["label"]
    _, r = np.unique(bank["room"], return_inverse=True)
    n_rooms = len(index["physical_rooms"])
    ends = index["prefix_end"].tolist()
    hold_rooms, requested = choose_holdout(y[:ends[0]], r[:ends[0]], n_rooms)
    held = np.isin(r, hold_rooms)
    fixed_test = np.flatnonzero(held[:ends[0]])
    state, before, stages, heads = State(), 0, [], []
    for j, (shot, end, name) in enumerate(zip(SHOTS, ends, HEAD_NAMES)):
        start = perf_counter()
        d = blocks_from_rows(x[before:end], y[before:end], r[before:end])
        merged = state.append(d)
        declared = index["class_room_rows"][j]
        require(len(state.blocks) == np.count_nonzero(declared)
                and all(int(declared[c, room]) == b.n for (c, room), b in state.blocks.items()), "delta class/room point counts differ from index")
        w, fit = parity(state, x[:end], y[:end], r[:end], n_rooms)
        active = len({room for _, room in state.blocks})
        row = {"name": name, "novel_shots_per_class": shot, "rows": end, "added_rows": end - before,
               "active_physical_rooms": active, "R_c": state.rc.tolist(), "base_rows_shared": BASE_ROWS,
               "existing_class_room_blocks_receiving_rows": merged, "fit": fit,
               "byte_math_incremental": wire_math(d, active), "byte_math_cold_full": wire_math(state.blocks, active),
               "training_apparent_diagnostic_not_heldout": diagnostic(x[:end] @ w, y[:end]),
               "local_fit_parity_and_accounting_seconds": perf_counter() - start}
        if len(fixed_test):
            hold_state = state.clone()
            removed = {key: b for key, b in hold_state.blocks.items() if key[1] in hold_rooms}
            for key in removed:
                hold_state.put(key, None)
            keep = ~held[:end]
            reduced, check = parity(hold_state, x[:end][keep], y[:end][keep], r[:end][keep], n_rooms)
            row["fixed_room_holdout"] = {"train_rows": int(keep.sum()), "train_R_c": hold_state.rc.tolist(),
                                         "withheld_rows_this_prefix": int((~keep).sum()), "room_overlap": 0,
                                         "fit": check, "scores_on_same_smallest_prefix_rows": diagnostic(x[fixed_test] @ reduced, y[fixed_test]),
                                         "byte_math_withdraw": wire_math({}, active - len(hold_rooms), len(hold_rooms)),
                                         "byte_math_restore": wire_math(removed, active)}
            require(not np.intersect1d(r[:end][keep], r[fixed_test]).size, "holdout room leakage")
            for key, b in removed.items():
                hold_state.put(key, b)
            row["fixed_room_holdout"]["W_restore_relative_fro"] = relative(w, solve(hold_state.stats())[0])
        else:
            row["fixed_room_holdout"] = {"status": "not_run_no_coverage_safe_common_room"}
        heads.append(w)
        stages.append(row)
        before = end
    return np.stack(heads).astype("<f8", copy=False), {"stages": stages,
            "holdout": {"seed": HOLDOUT_SEED, "requested_common_test_rows": requested,
                        "actual_common_test_rows": int(len(fixed_test)), "common_held_out_rooms": len(hold_rooms),
                        "fit_excludes_every_row_from_held_rooms_in_every_prefix": True,
                        "test_rows_fixed_to_smallest_prefix": True, "min_training_room_per_class": 1,
                        "no_room_or_row_fallback_when_coverage_blocks_holdout": True,
                        "not_used_to_choose_parameters_or_exported_full_training_heads": True},
            "wire_scope": "application-byte arithmetic only: LE upper Gram and first-moment sums with delta row counts; one per sending room; ACK plus R_c and W/ridge; no network, TLS or provisioning measured",
            "objective": "FP64 unnormalized raw X; row weight 1/(57*R_c*n_cr); lambda=.01*trace(G)/256; no intercept or source-probability calibration"}


def package(weights, identity, synthetic=False):
    require(weights.shape == (5, D, K) and weights.dtype == np.dtype("<f8") and np.isfinite(weights).all(), "bad coefficient axis")
    meta = {"schema": HEAD_SCHEMA, "scope": identity, "novel_shots": list(SHOTS), "branches": list(HEAD_NAMES),
            "score": "raw_features @ W[i]", "class_valid": "all 57", "bias": 0, "no_P0_or_fusion": True,
            "synthetic_only": synthetic}
    fp = io.BytesIO()
    np.savez_compressed(fp, schema=np.array(HEAD_SCHEMA), name=np.array(HEAD_NAMES), novel_shots=np.array(SHOTS, dtype="<i2"),
                        W=weights, class_valid=np.ones((5, K), dtype=bool), metadata=np.array(canon(meta).decode("ascii")))
    packed = fp.getvalue()
    with np.load(io.BytesIO(packed), allow_pickle=False, max_header_size=4096) as z:
        require(set(z.files) == {"schema", "name", "novel_shots", "W", "class_valid", "metadata"}
                and z["schema"].item() == HEAD_SCHEMA and tuple(z["name"]) == HEAD_NAMES
                and tuple(z["novel_shots"]) == SHOTS and same(z["W"], weights)
                and z["class_valid"].dtype == np.dtype(bool) and z["class_valid"].shape == (5, K) and z["class_valid"].all()
                and json.loads(z["metadata"].item()) == meta, "readout-only pack round trip failed")
    return packed


def shared_scores(raw_features, weights):
    """Score caller-owned frozen features once per head; does not load or save data."""
    x = np.asarray(raw_features, dtype=np.float64)
    require(x.ndim == 2 and x.shape[1] == D and weights.shape == (5, D, K)
            and np.isfinite(x).all() and np.isfinite(weights).all(), "invalid shared raw score axes")
    return tuple(x @ w for w in weights)


def synthetic(p, audit):
    rng = np.random.default_rng(20261130)
    prototype = rng.normal(0, 0.3, size=(K, D))
    columns = {k: [] for k in BANK}
    entries, records = [], []

    def add(c, scene, rank, src, m):
        values = (np.full(m, scene), np.arange(m, dtype="<i8"), rng.normal(size=(m, 3)).astype("<f4"),
                  (prototype[c] + rng.normal(0, 0.4, size=(m, D))).astype("<f4"), np.full(m, c, dtype="<i8"),
                  np.full(m, scene[:9]), np.full(m, rank, dtype="<i2"), np.full(m, src, dtype="<i2"))
        for k, v in zip(BANK, values):
            columns[k].append(v)

    for c in range(BASE):
        for j in (0, 1):
            add(c, f"scene{c+j:04d}_{2*c+j:02d}", 0, 0, 64)
    base = {f: np.concatenate(columns[f]).copy() for f in BANK[:6]}
    raw_ids = audit.DATASETS["sc200"][3]
    for rank in range(1, 11):
        for c in range(BASE, K):
            # Adjacent scan ranks can be a new scan of the same class in an existing room.
            room = f"scene{100 + (c-BASE)*5 + (rank-1)//2:04d}"
            scene = f"{room}_{rank:02d}"
            # Rank three puts later novel rows into candidate holdout rooms.
            if rank == 3 and c - BASE < 13:
                room = f"scene{c-BASE:04d}"
                scene = room + "_63"
            src = (c - BASE) * 10 + rank
            e = audit.Entry(src, raw_ids[c], c, rank, "train/" + scene, room)
            m = 1 + (rank + c) % 4
            add(c, scene, rank, src, m)
            entries.append(e)
            records.append(dict(scene=scene, room=room, label=c, raw_class=raw_ids[c], rank=rank, source_line=src,
                                original_mapping="identity", raw_points=m+5, authorized_points=m, selected_points=m))
    bank = {f: np.concatenate(v, axis=0) for f, v in columns.items()}
    index, _ = p.prefix_index(bank, entries)
    for arrays, layout in ((bank, bank_layout(len(bank["label"]))), (index, index_layout())):
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        restored = load_npz(stream.getvalue(), layout)
        require(all(same(arrays[k], restored[k]) for k in arrays), "synthetic producer NPZ contract failed")
    validate(bank, index, entries, records, base, p)
    bad_index = dict(index, prefix_end=index["prefix_end"].copy())
    bad_index["prefix_end"][1] -= 1
    changed_base = dict(base, feat=base["feat"].copy())
    changed_base["feat"][0, 0] += 1
    rejected = []
    for key, ix, bb in (("incorrect_prefix_end", bad_index, base), ("modified_base_row", index, changed_base)):
        try:
            validate(bank, ix, entries, records, bb, p)
        except ValueError:
            rejected.append(key)
    require(len(rejected) == 2, "negative validation failed")
    weights, result = fit_prefixes(bank, index)
    require(result["holdout"]["common_held_out_rooms"] > 0 and result["stages"][1]["existing_class_room_blocks_receiving_rows"] > 0
            and all(s["fixed_room_holdout"]["room_overlap"] == 0 and min(s["fixed_room_holdout"]["train_R_c"]) >= 1 for s in result["stages"]),
            "synthetic coverage or room overlap checks failed")
    require(result["stages"][2]["fixed_room_holdout"]["withheld_rows_this_prefix"] > result["holdout"]["actual_common_test_rows"]
            and all(s["fixed_room_holdout"]["scores_on_same_smallest_prefix_rows"]["rows"] == result["holdout"]["actual_common_test_rows"]
                    for s in result["stages"])
            and not choose_holdout(np.arange(K), np.arange(K), K)[0],
            "new rows in held rooms or coverage-blocked holdout were not tested")
    scores = shared_scores(bank["feat"][:3], weights)
    require(len(scores) == 5 and all(v.shape == (3, K) for v in scores), "shared scores axis changed")
    package(weights, {"kind": "synthetic_not_real_support"}, True)
    return {"schema": REPORT_SCHEMA, "status": "synthetic_only_completed", "real_support_accessed": False,
            "synthetic_tests_include_new_rows_in_held_room_and_coverage_blocked_holdout": True,
            "pack_only_validated_in_memory": True, "negative_validation_checks_passed": rejected,
            "max_central_W_relative_fro": max(s["fit"]["central_relative_fro"]["W"] for s in result["stages"]),
            "max_restored_W_relative_fro": max(s["fixed_room_holdout"]["W_restore_relative_fro"] for s in result["stages"]), **result}


def fresh_dir(value, support, base, assets):
    path = value.absolute()
    require(not os.path.lexists(path) and path.parent.resolve(strict=True) == path.parent
            and not any(path == root or path.is_relative_to(root) for root in (support, base))
            and path != assets, "output must be a new directory outside sealed input roots")
    return path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--support-dir", type=Path)
    cli.add_argument("--support-seal-sha256")
    cli.add_argument("--assets-dir", type=Path, default=Path(__file__).resolve().parent)
    cli.add_argument("--base-archive", type=Path, help="same producer-pinned base seal; defaults to its published A800 archive")
    export = cli.add_mutually_exclusive_group()
    export.add_argument("--check-inputs-only", action="store_true")
    export.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.synthetic:
        if any((args.support_seal_sha256, args.base_archive, args.check_inputs_only, args.out)):
            cli.error("synthetic mode is in-memory only and accepts no real-input or output options")
    elif not DIGEST.fullmatch(args.support_seal_sha256 or "") or not (args.check_inputs_only or args.out):
        cli.error("real mode requires --support-seal-sha256 and one of --check-inputs-only or --out")
    assets = args.assets_dir.resolve(strict=True)
    p, audit = refs(assets)
    with threadpool_limits(limits=1, user_api="blas"):
        blas = [{k: d[k] for k in ("internal_api", "num_threads")} for d in threadpool_info() if d["user_api"] == "blas"]
        require(all(d["num_threads"] <= 1 for d in blas) and os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU thread/visibility guard failed")
        if args.synthetic:
            doc = synthetic(p, audit)
            print(json_bytes(doc).decode("ascii"), end="")
            return
        support = args.support_dir.resolve(strict=True)
        base = (args.base_archive or p.BASE_ARCHIVE).resolve(strict=True)
        out = None if args.out is None else fresh_dir(args.out, support, base, assets)
        bank, index, identity, stages = load_training_support(support, args.support_seal_sha256, assets, base, p, audit)
        if args.check_inputs_only:
            print(json_bytes({"status": "validated_no_fit", "support": identity, "stages": stages}).decode("ascii"), end="")
            return
        w, evidence = fit_prefixes(bank, index)
        packed = package(w, identity)
        evidence.update(schema=REPORT_SCHEMA, status="completed_real_support_only", support=identity,
                        runtime={"isolated": True, "no_bytecode": True, "CUDA_VISIBLE_DEVICES": "", "blas": blas,
                                 "script_sha256": sha(Path(__file__).read_bytes())},
                        readouts={"file": "readouts.npz", "sha256": sha(packed), "bytes": len(packed), "shape": list(w.shape)},
                        persisted_support_rows_or_predictions=False, query_metrics=None)
        payload = json_bytes(evidence)
        out.mkdir(mode=0o700)
        for name, data in (("readouts.npz", packed), ("evidence.json", payload)):
            with (out / name).open("xb") as f:
                f.write(data)
            require(sha((out / name).read_bytes()) == sha(data), "cannot verify output read-back")
        seal = json_bytes({"status": "complete", "schema": REPORT_SCHEMA + "_seal", "support_seal_sha256": args.support_seal_sha256,
                           "files": {"readouts.npz": sha(packed), "evidence.json": sha(payload)}})
        with (out / "seal.json").open("xb") as f:
            f.write(seal)
        print(json.dumps({"out": str(out), "status": "complete", "seal_sha256": sha(seal)}), flush=True)


if __name__ == "__main__":
    main()
