"""FedFold3D E3/E5: CPU-only experiments on explicitly authorized support.

CLI: python -I -B elastic_robust.py [--history ROOT] [--e3-only | --e5-only]
Library: SupportBank -> iter_registrations(...) -> evidence and a ReadoutBank.
ReadoutBank.predict_all consumes one caller-owned frozen feature/p0 pair, never labels.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter
from types import ModuleType
import zipfile

THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
THREADS = 1
if __name__ == "__main__":
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise SystemExit("Use python -I -B")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in THREAD_VARS:
        os.environ[var] = str(THREADS)

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

K, D, REL = 57, 256, 0.01
TRI = np.triu_indices(D)
P = len(TRI[0])
TOL = 1e-10
E3_SEED, HOLDOUT_SEED, ATTACK_SEED = 30001130, 20001130, 50001130
E3_RATES, E5_RATES = (10, 20, 40), (10, 20, 30, 40)
ALPHA, GATE_FRACTION, GATE_QUALITY, TRIM = 0.4, 0.20, 0.25, 0.20
# Native base-first output taxonomies, not the mixed static GFS indices.
SC200_NAMES = (
    "refrigerator", "desk", "curtain", "bookshelf", "bed", "table", "window", "cabinet",
    "door", "chair", "floor", "wall", "trash can", "ceiling", "doorframe", "object", "shelf",
    "sink", "picture", "backpack", "couch", "box", "pillow", "radiator", "mirror", "whiteboard",
    "lamp", "toilet", "book", "monitor", "towel", "tv", "clothes", "coffee table", "office chair",
    "nightstand", "bag", "dresser", "toilet paper", "recycling bin", "kitchen cabinet", "bathtub",
    "telephone", "plant", "stool", "keyboard", "shoe", "jacket", "shower curtain", "armchair",
    "microwave", "computer tower", "bathroom vanity", "kitchen counter", "shower wall",
    "paper towel dispenser", "file cabinet",
)
SCPP_NAMES = (
    "wall", "floor", "door", "ceiling", "table", "window", "box", "ceiling lamp", "light switch",
    "cabinet", "chair", "heater", "monitor", "whiteboard", "office chair", "bottle", "doorframe",
    "keyboard", "window frame", "mouse", "paper", "blinds", "trash can", "telephone", "book",
    "shelf", "sink", "windowsill", "bag", "smoke detector",
)
SEMANTIC_GROUPS_BY_NAMES = {
    SC200_NAMES: (("wall", "shower wall"), ("door", "doorframe"),
                  ("chair", "couch", "office chair", "stool", "armchair"),
                  ("trash can", "recycling bin"), ("table", "desk", "coffee table"),
                  ("cabinet", "nightstand", "dresser", "kitchen cabinet", "file cabinet"),
                  ("shelf", "bookshelf"), ("sink", "bathroom vanity"),
                  ("picture", "mirror", "whiteboard"), ("backpack", "bag"),
                  ("curtain", "shower curtain"), ("monitor", "tv"), ("clothes", "jacket"),
                  ("refrigerator", "microwave")),
    SCPP_NAMES: (("wall", "floor", "ceiling"), ("door", "doorframe"),
                 ("window", "window frame", "windowsill", "blinds"), ("chair", "office chair"),
                 ("ceiling lamp", "smoke detector"), ("table", "cabinet", "shelf"),
                 ("keyboard", "mouse"), ("box", "bottle", "trash can", "bag"), ("paper", "book")),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8")).hexdigest()


@contextmanager
def cpu_blas():
    with threadpool_limits(limits=THREADS, user_api="blas"):
        observed = [{k: x[k] for k in ("internal_api", "num_threads", "version")}
                    for x in threadpool_info() if x["user_api"] == "blas"]
        require(all(x["num_threads"] <= THREADS for x in observed), "BLAS thread limit not effective")
        yield observed


def checked_p0(a, n, k=K):
    p = np.asarray(a)
    require(p.shape == (n, k) and p.dtype.kind == "f" and np.isfinite(p).all()
            and np.all((p >= 0) & (p <= 1))
            and np.allclose(p.sum(axis=1, dtype=np.float64), 1.0, rtol=0, atol=1e-5),
            f"expected finite normalized [N,{k}] source probabilities")
    return p


@dataclass(frozen=True)
class SupportBank:
    """Caller-attested ordered support arrays, one registration. No filesystem discovery."""

    features: np.ndarray
    labels: np.ndarray
    rooms: np.ndarray
    p0: np.ndarray
    registration: int
    shot: int
    authorization: str
    class_names: tuple = SC200_NAMES

    @property
    def k(self):
        return len(self.class_names)

    def __post_init__(self):
        x, y, rooms = map(np.asarray, (self.features, self.labels, self.rooms))
        names = tuple(self.class_names)
        require(names in SEMANTIC_GROUPS_BY_NAMES, "native 30/57-class ordering must be attested")
        require(x.ndim == 2 and x.shape[1] == D and len(x) > 0 and x.dtype.kind == "f"
                and np.isfinite(x).all(), "expected finite [N,256] support features")
        require(y.shape == rooms.shape == (len(x),) and y.dtype.kind in "iu"
                and np.all((y >= 0) & (y < len(names))), "support labels and rooms must align")
        require(rooms.dtype.kind in "iuUS" and not np.any(rooms < 0)
                if rooms.dtype.kind in "iu" else rooms.dtype.kind in "US"
                and np.all(np.char.str_len(np.char.strip(rooms)) > 0), "invalid support room IDs")
        require(isinstance(self.registration, int) and self.registration > 0
                and isinstance(self.shot, int) and self.shot > 0
                and isinstance(self.authorization, str) and self.authorization.strip(),
                "explicit registration, shot and support-only authorization required")
        x = np.array(x, dtype=np.float64, order="C", copy=True)
        norms = np.linalg.norm(x, axis=1)
        require(np.isfinite(norms).all() and np.all(norms > 0), "zero or invalid support feature norm")
        p = checked_p0(self.p0, len(x), len(names)).copy()
        object.__setattr__(self, "class_names", names)
        for name, a in (("features", x), ("labels", y.astype(np.int64, copy=True)),
                        ("rooms", rooms.copy()), ("p0", p)):
            a.flags.writeable = False
            object.__setattr__(self, name, a)


def counts(y, room, n_rooms, k=K):
    out = np.zeros((n_rooms, k), dtype=np.int64)
    np.add.at(out, (room, y), 1)
    return out


def sym(upper):
    out = np.empty((D, D), dtype=np.float64)
    out[TRI] = upper
    out[TRI[1], TRI[0]] = upper
    return out


@dataclass(frozen=True)
class ClassRoom:
    class_id: int
    rows: int
    upper: np.ndarray
    mean: np.ndarray


def room_blocks(x, y, room, n_rooms, k=K):
    """Client side: retain n, mean xx^T (upper triangle) and mean x per class-room."""
    before = perf_counter()
    grouped = np.argsort(room, kind="stable")
    rows_by_room = np.split(grouped, np.cumsum(np.bincount(room, minlength=n_rooms))[:-1])
    masks = counts(y, room, n_rooms, k)
    grouping_seconds = perf_counter() - before
    blocks, times = {}, {}
    for r, idx in enumerate(rows_by_room):
        if not len(idx):
            continue
        then = perf_counter()
        result = []
        for c in np.flatnonzero(masks[r]):
            v = x[idx[y[idx] == c]]
            upper = (v.T @ v)[TRI] / len(v)
            mean = v.mean(axis=0)
            upper.flags.writeable = mean.flags.writeable = False
            result.append(ClassRoom(int(c), len(v), upper, mean))
        blocks[r] = tuple(result)
        times[r] = perf_counter() - then
    return blocks, times, grouping_seconds


def row_weights(y, room, n_rooms, quality=None, *, k=K):
    table = counts(y, room, n_rooms, k)
    present = table > 0
    q = np.ones(n_rooms) if quality is None else quality
    q_sum = q @ present
    require(np.all(q_sum > 0), "cannot fit a missing class")
    return q[room] / (k * q_sum[y] * table[room, y])


def gram_rhs(x, y, a, k=K):
    weighted = x * a[:, None]
    return x.T @ weighted, weighted.T @ np.eye(k, dtype=np.float64)[y]


@dataclass(frozen=True)
class Solution:
    g: np.ndarray
    h: np.ndarray
    W: np.ndarray
    trace: float
    ridge: float
    residual: float

    def record(self):
        return {"trace_g": self.trace, "lambda_actual": self.ridge,
                "solve_relative_residual": self.residual, "W_sha256_fp64_le": sha_array(self.W)}


def solve(g, h):
    trace = float(np.trace(g))
    ridge = REL * trace / D
    require(math.isfinite(ridge) and ridge > 0 and np.isfinite(g).all() and np.isfinite(h).all(),
            "ridge needs finite moments and positive trace")
    system = g.copy()
    system.flat[::D + 1] += ridge
    head = np.linalg.solve(system, h)
    residual = float(np.linalg.norm(system @ head - h) / max(float(np.linalg.norm(h)), 1e-30))
    require(np.isfinite(head).all() and math.isfinite(residual) and residual <= 1e-8,
            "ridge residual exceeds 1e-8")
    return Solution(g, h, head, trace, ridge, residual)


def delta(ref, trial):
    diff = trial - ref
    return {"max_abs": float(np.abs(diff).max()),
            "fro_relative": float(np.linalg.norm(diff) / max(float(np.linalg.norm(ref)), 1e-30))}


def compare(ref, trial):
    differences = {key: delta(getattr(ref, key.lower() if key != "W" else key),
                              getattr(trial, key.lower() if key != "W" else key)) for key in ("G", "H", "W")}
    differences.update(trace_abs_error=abs(ref.trace - trial.trace),
                       ridge_abs_error=abs(ref.ridge - trial.ridge))
    require(all(differences[k]["fro_relative"] <= TOL for k in ("G", "H", "W"))
            and differences["ridge_abs_error"] <= TOL * max(1.0, ref.ridge), "central/elastic mismatch")
    return differences


class ElasticState:
    """Exact class-room sufficient statistics for expanding or withdrawing whole rooms.

    Room slot IDs are caller-owned integer ordinals. No row data is retained.
    fit() returns None if any requested coverage is missing; K never shrinks.
    """

    def __init__(self, k=K):
        require(k in (30, 57), "invalid native class dimension")
        self.k = k
        self.active = {}
        self.rc = np.zeros(k, dtype=np.int64)
        self.n = np.zeros(k, dtype=np.int64)
        self.qsum = np.zeros(k, dtype=np.float64)
        self.gsum = np.zeros((k, P), dtype=np.float64)
        self.hsum = np.zeros((k, D), dtype=np.float64)

    @staticmethod
    def _check_quality(quality):
        require(math.isfinite(quality) and 0 < quality <= 1, "quality must be in (0,1]")

    def _accumulate(self, blocks, sign, q_delta):
        for b in blocks:
            c = b.class_id
            self.rc[c] += sign
            self.n[c] += sign * b.rows
            if self.rc[c] == 0:
                self.qsum[c] = 0
                self.gsum[c].fill(0)
                self.hsum[c].fill(0)
            else:
                self.qsum[c] += q_delta
                self.gsum[c] += q_delta * b.upper
                self.hsum[c] += q_delta * b.mean

    def join(self, slot, blocks, quality=1.0):
        self._check_quality(quality)
        require(isinstance(slot, int) and 0 <= slot < 2**32 and slot not in self.active,
                "duplicate or invalid room slot")
        blocks = tuple(blocks)
        ids = [b.class_id for b in blocks]
        require(ids and ids == sorted(set(ids)) and 0 <= ids[0] <= ids[-1] < self.k
                and all(b.rows > 0 and b.upper.shape == (P,) and b.mean.shape == (D,) for b in blocks),
                "invalid room blocks")
        self.active[slot] = (blocks, quality)
        self._accumulate(blocks, 1, quality)

    def withdraw(self, slot):
        blocks, quality = self.active.pop(slot)
        self._accumulate(blocks, -1, -quality)
        return blocks, quality

    def set_quality(self, slot, quality):
        self._check_quality(quality)
        blocks, old = self.active[slot]
        self._accumulate(blocks, 0, quality - old)
        self.active[slot] = (blocks, quality)

    def coverage(self, minimum=1):
        present = self.rc > 0
        return {"active_rooms": len(self.active), "active_rows": int(self.n.sum()),
                "R_c": self.rc.tolist(), "quality_sum_by_class": self.qsum.tolist(),
                "covered_classes": int(present.sum()), "missing_classes": np.flatnonzero(~present).tolist(),
                "below_required_room_count_classes": np.flatnonzero(self.rc < minimum).tolist(),
                "minimum_rooms_per_class_required": minimum,
                # Available mass before the fit guard; missing classes are not renormalized.
                "available_class_mass_sum": int(present.sum()) / self.k}

    def fit(self, minimum=1):
        if np.any(self.rc < minimum):
            return None
        require(np.isfinite(self.qsum).all() and np.all(self.qsum > 0), "invalid room quality sum")
        a = 1.0 / (self.k * self.qsum)
        return solve(sym(a @ self.gsum), (a[:, None] * self.hsum).T)


FRAME = struct.Struct("<4sIII")  # verb, ordinal/status, revision, payload bytes
JOIN_COUNT = struct.Struct("<H")
BLOCK = struct.Struct("<HI")  # class ID, row count
F64 = struct.Struct("<d")


def f64_bytes(a):
    return np.asarray(a, dtype="<f8", order="C").tobytes()


def frame(verb, target, revision, data=b""):
    return FRAME.pack(verb, target, revision, len(data)) + data


def unframe(message, expected, revision):
    verb, target, seq, length = FRAME.unpack_from(message)
    require(verb == expected and seq == revision and len(message) == FRAME.size + length,
            "wrong wire verb, version or length")
    return target, memoryview(message)[FRAME.size:]


def encode_join(slot, blocks, quality, revision):
    parts = [F64.pack(quality), JOIN_COUNT.pack(len(blocks))]
    for b in blocks:
        parts.extend((BLOCK.pack(b.class_id, b.rows), f64_bytes(b.upper), f64_bytes(b.mean)))
    return frame(b"JOIN", slot, revision, b"".join(parts))


def decode_join(msg, revision, k=K):
    slot, data = unframe(msg, b"JOIN", revision)
    quality, = F64.unpack_from(data)
    n, = JOIN_COUNT.unpack_from(data, F64.size)
    offset = F64.size + JOIN_COUNT.size
    stride = BLOCK.size + (P + D) * 8
    require(0 < n <= k and len(data) == offset + n * stride, "wrong join block length")
    blocks = []
    for _ in range(n):
        c, rows = BLOCK.unpack_from(data, offset)
        flat = np.frombuffer(data, dtype="<f8", count=P + D, offset=offset + BLOCK.size)
        require(np.isfinite(flat).all(), "nonfinite join block")
        blocks.append(ClassRoom(c, rows, flat[:P], flat[P:]))
        offset += stride
    return slot, tuple(blocks), quality


class Wire:
    def __init__(self):
        self.sizes = {}

    def add(self, name, msg):
        self.sizes.setdefault(name, []).append(len(msg))
        return msg

    def record(self, active):
        buckets = {name: {"messages": len(sizes), "bytes": sum(sizes), "min_bytes": min(sizes),
                          "max_bytes": max(sizes)} for name, sizes in self.sizes.items()}
        total = sum(sum(x) for x in self.sizes.values())
        broadcast = sum(sum(x) for k, x in self.sizes.items() if k.endswith("broadcast"))
        return {"by_message": buckets, "total_logical_shared_broadcast_bytes": total,
                "total_if_broadcast_unicast_to_each_active_room_bytes": total + (active - 1) * broadcast,
                "join_and_withdraw_uplink_bytes": sum(sum(self.sizes.get(k, ())) for k in ("join_up", "withdraw_up"))}


def wire_update(state, blocks, additions, removals, revision, minimum=1, quality=None):
    require(len(set(additions)) == len(additions) and len(set(removals)) == len(removals)
            and set(additions).isdisjoint(state.active) and set(removals).issubset(state.active),
            "invalid room membership transition")
    started = perf_counter()
    wire = Wire()
    for r in removals:
        slot, data = unframe(wire.add("withdraw_up", frame(b"DROP", r, revision)), b"DROP", revision)
        require(not data, "withdraw must not send stats")
        state.withdraw(slot)
        wire.add("withdraw_ack", frame(b"DACK", slot, revision))
    for r in additions:
        q = 1.0 if quality is None else quality[r]
        message = wire.add("join_up", encode_join(r, blocks[r], q, revision))
        state.join(*decode_join(message, revision, state.k))
        wire.add("join_ack", frame(b"JACK", r, revision))
    updated = perf_counter()
    fit = state.fit(minimum)
    solved = perf_counter()
    # All active rooms receive class coverage and, only when covered, the new readout.
    coverage = state.rc.astype("<u4").tobytes() + f64_bytes(state.qsum)
    wire.add("coverage_broadcast", frame(b"COVR", int(fit is not None), revision, coverage))
    if fit is not None:
        wire.add("readout_broadcast", frame(b"HEAD", state.k, revision, F64.pack(fit.ridge) + f64_bytes(fit.W)))
    elapsed = perf_counter() - started
    return fit, {"wire": wire.record(len(state.active)),
                 "seconds": {"encode_decode_and_state_update": updated - started,
                             "form_G_H_and_solve": solved - updated,
                             "encode_broadcast_and_total": elapsed}}


def e3_trial(state, all_blocks, add, drop, rev, x, y, room, n_rooms, client_times, minimum, quality=None):
    fit, event = wire_update(state, all_blocks, add, drop, rev, minimum=minimum, quality=quality)
    event["joined_rooms"] = len(add)
    event["withdrawn_rooms"] = len(drop)
    event["added_client_build_seconds_component_measured_separately"] = sum(client_times[r] for r in add)
    event["coverage"] = state.coverage(minimum)
    began = perf_counter()
    mask = np.isin(room, list(state.active))
    xx, yy, rr = x[mask], y[mask], room[mask]
    k = state.k
    table = counts(yy, rr, n_rooms, k)
    present = table > 0
    q = np.ones(n_rooms) if quality is None else quality
    expected_rc, expected_q = present.sum(axis=0), q @ present
    require(np.array_equal(state.rc, expected_rc) and np.array_equal(state.n, table.sum(axis=0))
            and np.allclose(state.qsum, expected_q, rtol=0, atol=1e-12), "incremental count/quality mismatch")
    if np.any(expected_rc < minimum):
        require(fit is None, "coverage guard did not block the fit")
        reason = "not_fit_missing_class" if np.any(expected_rc == 0) else "not_fit_below_room_floor"
        event.update(status=reason, central_reference_seconds=perf_counter() - began,
                     normalized_weight_mass=None, fit=None, central_delta=None)
    else:
        a = q[rr] / (k * expected_q[yy] * table[rr, yy])
        ref = solve(*gram_rhs(xx, yy, a, k))
        event["central_reference_seconds"] = perf_counter() - began
        masses = np.bincount(yy, weights=a, minlength=k)
        max_mass_error = float(np.max(np.abs(masses - 1.0 / k)))
        require(abs(float(a.sum()) - 1.0) <= 1e-12 and max_mass_error < 1e-12,
                "normalized mass or per-class mass is wrong")
        event.update(status="fit", normalized_weight_mass=float(a.sum()),
                     max_error_in_mass_per_class=max_mass_error, fit=fit.record(),
                     central_reference=ref.record(), central_delta=compare(ref, fit))
    return fit, event


def allowed_drops(order, presence, minimum):
    remaining = presence.sum(axis=0)
    out = []
    for r in order:
        candidate = remaining - presence[r]
        if np.all(candidate >= minimum):
            out.append(int(r))
            remaining = candidate
    return out


def run_e3(bank):
    """Use simulated sites (one physical support room each); never infer on query data."""
    began = perf_counter()
    x, y = bank.features, bank.labels
    sites, room = np.unique(bank.rooms, return_inverse=True)
    n_rooms = len(sites)
    k = bank.k
    table = counts(y, room, n_rooms, k)
    present = table > 0
    minimum = 2 if np.all(present.sum(axis=0) >= 2) else 1
    order = np.random.default_rng(E3_SEED).permutation(n_rooms).tolist()
    safe = allowed_drops(order, present, minimum)
    blocks, client_times, grouping = room_blocks(x, y, room, n_rooms, k)
    rev = 0

    def step(state, add=(), drop=(), quality=None):
        nonlocal rev
        rev += 1
        return e3_trial(state, blocks, add, drop, rev, x, y, room, n_rooms, client_times, minimum, quality)

    state = ElasticState(k)
    baseline, cold = step(state, order)
    rates = []
    old_a = row_weights(y, room, n_rooms, k=k) if baseline is not None else None
    for pct in E3_RATES:
        need = (pct * n_rooms + 50) // 100
        selected = safe[:need]
        after_drop, drop = step(state, drop=selected)
        final, join = step(state, selected)
        naive = None
        if after_drop is not None and old_a is not None:
            keep = ~np.isin(room, selected)
            stale = solve(*gram_rhs(x[keep], y[keep], old_a[keep], k))
            naive = {"retained_frozen_weight_mass": float(old_a[keep].sum()),
                     "recomputed_ridge_on_wrong_gram": stale.ridge,
                     "wrong_frozen_weight_deltas": {"G": delta(after_drop.g, stale.g),
                                                    "H": delta(after_drop.h, stale.h),
                                                    "W": delta(after_drop.W, stale.W)}}
        _, raw_drop = step(state, drop=order[:need])
        step(state, order[:need])
        rates.append({"target_pct_of_full_snapshot": pct, "requested_rooms": need,
                      "coverage_constrained_rooms": len(selected), "coverage_shortfall_rooms": need - len(selected),
                      "withdraw_pct_of_full_snapshot": 100.0 * len(selected) / n_rooms,
                      "join_pct_of_pre_join_rooms": 100.0 * len(selected) / max(1, n_rooms - len(selected)),
                      "coverage_constrained_withdraw": drop, "coverage_constrained_rejoin": join,
                      "unconstrained_seeded_withdraw": raw_drop, "frozen_weight_negative_control": naive,
                      "roundtrip_delta": compare(baseline, final) if baseline is not None else None})
    # Exercise real positive quality in the same state without replacing the q=1 objective.
    q = np.ones(n_rooms)
    q[np.asarray(order[::3], dtype=int)] = GATE_QUALITY
    weighted = ElasticState(k)
    _, weighted_start = step(weighted, order, quality=q)
    _, weighted_drop = step(weighted, drop=safe[:(10 * n_rooms + 50) // 100], quality=q)
    _, weighted_rejoin = step(weighted, safe[:(10 * n_rooms + 50) // 100], quality=q)
    del weighted, state
    singles, batches = [], []
    state = ElasticState(k)
    cumulative = 0
    for r in order[:10]:
        _, item = step(state, [r])
        cumulative += item["wire"]["total_logical_shared_broadcast_bytes"]
        singles.append({"number_of_sites": len(state.active), "cumulative_logical_wire_bytes": cumulative, **item})
    state = ElasticState(k)
    core = set(order) - set(safe)
    ranked_batches = [[r for r in order if r in core]] + [part.tolist() for part in np.array_split(safe, 9)]
    cumulative = 0
    for idx, part in enumerate(ranked_batches, 1):
        if not part and not state.active:
            continue
        _, item = step(state, part)
        cumulative += item["wire"]["total_logical_shared_broadcast_bytes"]
        batches.append({"number_of_batches": idx, "empty_batch": not part, "cumulative_logical_wire_bytes": cumulative,
                        **item})
    main_complete = baseline is not None and all(r["coverage_shortfall_rooms"] == 0 for r in rates)
    return {"status": "completed" if main_complete else "partial", "seed": E3_SEED, "support_rooms": n_rooms,
            "protocol": {"shot_never_changes": bank.shot, "native_classes": k, "minimum_rooms_per_class": minimum,
                         "coverage_policy": "seeded nested greedy withdrawal; keep two rooms per class when possible in the input, one otherwise; never renormalize missing classes",
                         "used_one_room_fallback_for_input_with_class_under_two_rooms": minimum == 1,
                         "mathematical_minimum_for_ridge": 1,
                         "denominator": "requested withdrawal/rejoin group is a fraction of the original room snapshot",
                         "batch_1_is_coverage_seed_prepared_using_only_authorized_class_presence": True,
                         "base_objective": "a_i=q_r/(K*n_cr*sum_active_q_for_c), q_r=1 in main trials",
                         "timing": "single local wall-clock observation per transition; no network, disk, or frozen forward",
                         "wire": "actual FP64/LE application frames incl. site ordinals, revisions, lengths, class/row counts, quality, acknowledgements, R_c broadcast and W/ridge broadcast; excludes provisioning and network/TLS/auth; no DP",
                         "client_blocks_cached_before_transition": True,
                         "withdraw_requires_server_retention_of_room_blocks": True,
                         "withdraw_exact_recomputation_not_formal_unlearning_or_erasure": True},
            "client_block_build_wall_seconds_including_grouping": grouping + sum(client_times.values()),
            "initial_full_load": cold, "percentage_transitions": rates,
            "quality_weighted_check": {"quality_rule": "seeded every third room q=0.25, otherwise q=1; stress test only",
                                       "initial": weighted_start, "withdraw": weighted_drop, "rejoin": weighted_rejoin},
            "cold_one_to_ten_individual_sites": singles, "coverage_seed_one_to_ten_batches": batches,
            "wall_seconds": perf_counter() - began}


def support_holdout(y, room, n_rooms, k):
    table = counts(y, room, n_rooms, k)
    rc = (table > 0).sum(axis=0)
    target = math.ceil(0.2 * len(y))
    test_rooms = []
    held = 0
    for r in np.random.default_rng(HOLDOUT_SEED).permutation(n_rooms):
        new_rc = rc - (table[r] > 0)
        if np.all(new_rc >= 2):
            test_rooms.append(int(r))
            rc = new_rc
            held += int(table[r].sum())
            if held >= target:
                break
    return np.isin(room, test_rooms), target


def attack_plan(y, room, n_rooms, class_names):
    """Same nested row positions for both attacks; one clean anchor per original pair."""
    local_id = {name: i for i, name in enumerate(class_names)}
    groups = SEMANTIC_GROUPS_BY_NAMES[class_names]
    neighbors = {local_id[c]: tuple(local_id[t] for t in g if t != c) for g in groups for c in g}
    require(len(neighbors) == sum(map(len, groups)), "overlapping semantic groups")
    rng = np.random.default_rng(ATTACK_SEED)
    eligible = []
    # Keep some rooms unexposed even at the largest attack, to define site AUROC.
    room_order = rng.permutation(n_rooms)[:max(1, n_rooms - 1)]
    for r in room_order:
        exposed = rng.permutation(np.flatnonzero(room == r))
        anchors = set()
        for i in exposed:
            c = int(y[i])
            if c not in anchors:
                anchors.add(c)
            elif c in neighbors:
                eligible.append(int(i))
    target = (max(E5_RATES) * len(y) + 50) // 100
    chosen = np.asarray(eligible[:target], dtype=np.int64)
    near_rng, uniform_rng = (np.random.default_rng(s) for s in (ATTACK_SEED + 1, ATTACK_SEED + 2))
    similar = np.array([near_rng.choice(neighbors[int(y[i])]) for i in chosen], dtype=np.int64)
    uniform = uniform_rng.integers(0, len(class_names) - 1, size=len(chosen), dtype=np.int64)
    uniform += uniform >= y[chosen]
    return chosen, {"semantic_near": similar, "uniform_label": uniform}, len(eligible), len(room_order)


def auc(scores, positives):
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if not n_pos or not n_neg:
        return None
    order = np.argsort(scores, kind="stable")
    _, starts, size = np.unique(scores[order], return_index=True, return_counts=True)
    ranks = np.repeat(starts + 0.5 * (size + 1), size)
    return float((ranks[positives[order]].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def label_gap(scores, y):
    return scores.max(axis=1) - scores[np.arange(len(y)), y]


def loso_scores(state, x, room):
    scores = np.empty((len(x), state.k), dtype=np.float64)
    worst = 0.0
    for r in sorted(state.active):
        blocks, q = state.withdraw(r)
        try:
            fit = state.fit()
            require(fit is not None, "LOSO needs two physical rooms for every class before cross-fit")
            mask = room == r
            scores[mask] = x[mask] @ fit.W
            worst = max(worst, fit.residual)
        finally:
            state.join(r, blocks, q)
    return scores, worst


def robust_control(blocks, arm, k):
    by_class = [[] for _ in range(k)]
    for room in blocks.values():
        for b in room:
            by_class[b.class_id].append(b)
    upper, h = np.zeros(P), np.empty((D, k))
    trimmed = 0
    for c, group in enumerate(by_class):
        grams = np.stack([b.upper for b in group])
        rhs = np.stack([b.mean for b in group])
        if arm == "median_psd":
            g_c, h_c = np.median(grams, axis=0), np.median(rhs, axis=0)
        else:
            q = int(TRIM * len(group))
            if q > 0:
                trimmed += 1
                grams.sort(axis=0)
                rhs.sort(axis=0)
                grams, rhs = grams[q:-q], rhs[q:-q]
            g_c, h_c = grams.mean(axis=0), rhs.mean(axis=0)
        upper += g_c / k
        h[:, c] = h_c / k
    g = sym(upper)
    eig, vectors = np.linalg.eigh(g)
    psd = (vectors * np.maximum(eig, 0)) @ vectors.T
    repaired = (psd + psd.T) * 0.5
    fit = solve(repaired, h)
    return fit, {"negative_eigs_before_projection": int((eig < 0).sum()), "min_eig_before": float(eig[0]),
                 "projection_delta": delta(g, repaired),
                 "classes_with_nonzero_trim_each_tail": trimmed if arm == "trimmed_psd" else None}


def softmax(scores, temperature):
    centered = (scores - scores.max(axis=1, keepdims=True)) / temperature
    exp = np.exp(centered)
    return exp / exp.sum(axis=1, keepdims=True)


def train_temperature(scores, y, a):
    """Common calibration from the unguarded raw LOSO training predictions only."""
    s = scores - scores.max(axis=1, keepdims=True)
    assigned = s[np.arange(len(y)), y]
    lo, hi = 1e-4, 1e4
    for _ in range(48):
        mid = (lo + hi) / 2
        deriv = a @ ((softmax(s, 1 / mid) * s).sum(axis=1) - assigned)
        if deriv > 0:
            hi = mid
        else:
            lo = mid
    return 2.0 / (lo + hi)


@dataclass(frozen=True)
class Readout:
    W: np.ndarray
    temperature: float
    alpha: float


class ReadoutBank:
    """In-memory coefficients and fusion parameters; the CPU trial persists no weights or predictions."""

    def __init__(self, heads, k=K):
        self.heads = dict(heads)
        self.k = k

    def predict_all(self, frozen_features, p0):
        """Yield (arm, fused probabilities) from a shared frozen forward, in that order.

        Call with batches if needed. Raw scores are also available as x @ entry.W.
        Invalid or zero feature rows retain the source probability. No labels accepted.
        """
        x = np.asarray(frozen_features, dtype=np.float64)
        require(x.ndim == 2 and x.shape[1] == D, "expected [N,256] shared features")
        p = checked_p0(p0, len(x), self.k)
        yield "source_p0", p
        valid = np.isfinite(x).all(axis=1)
        norms = np.linalg.norm(x[valid], axis=1)
        valid[valid] = (norms > 0) & np.isfinite(norms)
        with cpu_blas():
            for name, head in self.heads.items():
                prob = p.astype(np.float64, copy=True)
                if valid.any():
                    logits = x[valid] @ head.W
                    mixed = (1.0 - head.alpha) * prob[valid] + head.alpha * softmax(logits, head.temperature)
                    prob[valid] = mixed / mixed.sum(axis=1, keepdims=True)
                yield name, prob


def holdout_metrics(scores, labels, probabilities=False):
    good = scores.argmax(axis=1) == labels
    cls = np.unique(labels)
    result = {"top1": float(good.mean()),
              "macro_top1_over_present_classes": float(np.mean([good[labels == c].mean() for c in cls]))}
    if probabilities:
        result["nll"] = float(-np.log(np.maximum(scores[np.arange(len(labels)), labels], 1e-15)).mean())
    return result


def run_e5(bank):
    began = perf_counter()
    x, y, p0 = bank.features, bank.labels, bank.p0
    sites, room = np.unique(bank.rooms, return_inverse=True)
    k = bank.k
    test, target = support_holdout(y, room, len(sites), k)
    if not np.any(test):
        return ({"status": "not_run", "reason": "no_disjoint_support_holdout_preserving_two_training_rooms_per_class",
                 "R_c_at_input": (counts(y, room, len(sites), k) > 0).sum(axis=0).tolist()}, ReadoutBank({}, k))
    train = ~test
    cx, cy, cp0 = x[train], y[train], p0[train]
    tx, ty, tp0 = x[test], y[test], p0[test]
    train_rooms, cr = np.unique(room[train], return_inverse=True)
    test_rooms = np.unique(room[test])
    require(len(np.intersect1d(train_rooms, test_rooms)) == 0, "non-disjoint support rooms")
    n_rooms = len(train_rooms)
    clean_present = counts(cy, cr, n_rooms, k) > 0
    require(np.all(clean_present.sum(axis=0) >= 2), "support split must permit LOSO")
    choices, destinations, plan_capacity, pool_size = attack_plan(cy, cr, n_rooms, bank.class_names)
    n_per_room = np.bincount(cr, minlength=n_rooms)
    evidence = []
    heads = {}
    cases = [("clean", 0)] + [(mode, pct) for mode in destinations for pct in E5_RATES]
    for mode, pct in cases:
        started = perf_counter()
        observed = cy.copy()
        requested = (pct * len(cy) + 50) // 100
        sel = choices[:requested]
        if requested:
            observed[sel] = destinations[mode][:len(sel)]
        flipped = observed != cy
        require(int(flipped.sum()) == len(sel), "an injected label failed to change")
        present = counts(observed, cr, n_rooms, k) > 0
        require(np.all(present | ~clean_present) and np.all(present.sum(axis=0) >= 2),
                "injection failed the shared coverage guard")
        blocks, build, group_seconds = room_blocks(cx, observed, cr, n_rooms, k)
        state = ElasticState(k)
        for r, local in blocks.items():
            state.join(r, local)
        raw = state.fit()
        a = row_weights(observed, cr, n_rooms, k=k)
        central_check = compare(solve(*gram_rhs(cx, observed, a, k)), raw)
        scores, worst = loso_scores(state, cx, cr)
        temperature = train_temperature(scores, observed, a)
        room_positive = np.bincount(cr, weights=flipped, minlength=n_rooms) > 0

        def detect(values):
            gaps = label_gap(values, observed)
            site_gap = np.bincount(cr, weights=gaps, minlength=n_rooms) / n_per_room
            return {"row_AUROC": auc(gaps, flipped), "room_AUROC": auc(site_gap, room_positive)}, site_gap

        loso_auc, anomaly = detect(scores)
        p0_auc, _ = detect(cp0)
        order = np.lexsort((np.arange(n_rooms), -anomaly))
        gated = order[:math.ceil(GATE_FRACTION * n_rooms)]
        fits = {"raw_sgca": (raw, {"central_delta": central_check})}
        for arm in ("median_psd", "trimmed_psd"):
            fits[arm] = robust_control(blocks, arm, k)
        for r in gated:
            state.set_quality(int(r), GATE_QUALITY)
        gated_fit = state.fit()
        q = np.ones(n_rooms)
        q[gated] = GATE_QUALITY
        gated_check = compare(solve(*gram_rhs(cx, observed, row_weights(observed, cr, n_rooms, q, k=k), k)), gated_fit)
        fits["loso_gate"] = (gated_fit, {"central_delta": gated_check,
                                         "quality_sum_by_class": state.qsum.tolist()})
        case_name = "clean" if not pct else f"{mode}.p{pct}"
        local_heads = {}
        arms = {}
        for arm, (fit, info) in fits.items():
            w = fit.W
            w.flags.writeable = False
            name = f"{case_name}.{arm}"
            local_heads[name] = Readout(w, temperature, ALPHA)
            arms[arm] = {"readout_key": name, "fit": fit.record(), **info,
                         "held_out_ridge_only": holdout_metrics(tx @ w, ty)}
        for name, mixed in ReadoutBank(local_heads, k).predict_all(tx, tp0):
            if name != "source_p0":
                arms[name.rsplit(".", 1)[1]]["held_out_shared_p0_fusion"] = holdout_metrics(mixed, ty, probabilities=True)
        heads.update(local_heads)
        evidence.append({"attack": mode, "target_pct_of_training_rows": pct,
                         "status": "completed" if len(sel) == requested else "partial_attack_capacity",
                         "requested_flips": requested, "realized_flips": len(sel),
                         "fraction_of_training_rows_flipped": len(sel) / len(cy),
                         "rooms_with_injected_flip": int(room_positive.sum()),
                         "rooms_without_injected_flip": int((~room_positive).sum()),
                         "observed_R_c": present.sum(axis=0).tolist(),
                         "newly_added_class_room_pairs": int((present & ~clean_present).sum()),
                         "lost_original_class_room_pairs": 0,
                         "detection": {"p0_support_margin": p0_auc, "raw_ridge_training_LOSO_margin": loso_auc,
                                       "max_LOSO_relative_solve_residual": worst,
                                       "auc_null_when_no_positive_or_negative": True},
                         "gated_rooms": len(gated), "gate_positive_rooms": int(room_positive[gated].sum()),
                         "common_fusion_temperature": temperature, "arms": arms,
                         "client_block_build_wall_seconds": group_seconds + sum(build.values()),
                         "wall_seconds": perf_counter() - started})
        del state, blocks
    return ({"status": "completed" if all(c["status"] == "completed" for c in evidence) else "partial",
             "holdout": {"design": "frozen_room_disjoint_holdout_then_noise_and_fit_only_on_train",
                         "seed": HOLDOUT_SEED, "target_held_out_rows": target,
                         "training_rows": len(cy), "held_out_rows": len(ty),
                         "training_rooms": n_rooms, "held_out_rooms": len(test_rooms), "overlap_rooms": 0,
                         "clean_training_R_c": clean_present.sum(axis=0).tolist(),
                         "evaluated_class_count": int(len(np.unique(ty))),
                         "classes_absent_from_held_out": np.setdiff1d(np.arange(k), ty).tolist(),
                         "frozen_source_baseline": holdout_metrics(tp0, ty, probabilities=True),
                         "preexisting_frozen_backbone_not_claimed_unseen_on_support": True,
                         "held_out_not_used_in_fit_gate_or_calibration": True},
             "protocol": {"corruption_seed": ATTACK_SEED, "class_order": "frozen_native_base_first",
                          "native_class_names": list(bank.class_names),
                          "semantic_class_groups_by_name": [list(g) for g in SEMANTIC_GROUPS_BY_NAMES[bank.class_names]],
                          "semantic_indices_rederived_from_names": True,
                          "semantic_label_SEED": ATTACK_SEED + 1, "uniform_label_SEED": ATTACK_SEED + 2,
                          "scope": "support-only injected relabels; no shot change, query evaluation or Byzantine claim",
                          "paired_anchors": "same nested positions for both modes and all arms; simple room-clustered attack; original class-room pairs all survive; wrong labels can add class-room pairs, R_c reported",
                          "uniform_labels": "uniform over all 56 alternatives conditional on selected paired rows",
                          "semantic_labels": "uniform among predeclared related categories, not strict synonyms",
                          "candidate_room_pool_size": pool_size, "anchor_safe_rows_in_pool": plan_capacity,
                          "minimum_two_rooms_per_class_shared": True,
                          "ridge_rel": REL, "trim_fraction_per_tail_floor": TRIM,
                          "robust_controls": "per-class coordinatewise across room means for G and H; average across native classes; eigenclip symmetric aggregate G then recompute trace ridge",
                          "loso_gate": "top ceil(0.2 R) by mean LOSO score gap in train; q=0.25 there and 1 elsewhere; renormalize quality within each class; never deletes coverage",
                          "gate_fraction": GATE_FRACTION, "gated_room_quality": GATE_QUALITY,
                          "gate_ignores_oracle_flip_flags": True,
                          "common_fusion": "fixed alpha; one positive temperature per condition fitted with observed training labels and raw training LOSO scores, shared by all fitted arms",
                          "fusion_alpha": ALPHA, "shared_cached_frozen_feature_and_p0": True,
                          "frozen_forward_executed_in_this_cpu_run": False,
                          "query_readout_bank": "in-memory only; accepts shared feature/p0 from one caller-owned frozen forward; no ground truth parameter",
                          "query_metrics": None},
             "conditions": evidence, "wall_seconds": perf_counter() - began}, ReadoutBank(heads, k))


# The real demo binds only to the specific prior probe's sealed support snapshot.
SUPPORT = "20261107_native_semantics_n7/source_cache_attempt1/"
MEMORY = "20261106_selective_d1/bank_snapshot/"
SELECT = "20261108_score_calibration/select_attempt1/"
SOURCE_SHA = "3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920"
MEMORY_SHA = "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
MANIFEST_SHA = "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
OOF_SHA = "74e1eb152e5ac821fb1fce42997f133977125b9a4ba7912140c49fc71c737f93"
MODEL_SHA = "8eda46ba94e2b5c54fb741814c727f601e0c0b31f6937d3842061a77fbf86077"
CACHE_SEAL_SHA = "b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018"
SELECT_SEAL_SHA = "0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da"
READOUT_SHA = "66baa475ed1ad7cb6599438306dbb97b0485f4f4b9fac5ab463ca1b37f7c2044"
CHECKPOINT_SHA = "9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65"
MAX_FILE = 64 * 1024**2
ARMS_ARCHIVED = ("linear", "random_linear", "random_relu")


def safe_path(root, name):
    path = root / name
    require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= MAX_FILE,
            "unexpected sealed input file")
    return path


def read_bound_json(root, name, sha):
    data = safe_path(root, name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == sha, "sealed JSON digest mismatch")
    return json.loads(data)


def read_bound_npz(root, name, sha, members, keys):
    with safe_path(root, name).open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == sha, "sealed archive digest mismatch")
        stream.seek(0)
        with zipfile.ZipFile(stream) as z:
            names = z.namelist()
            require(len(names) == len(members) and set(names) == {k + ".npy" for k in members}
                    and sum(info.file_size for info in z.infolist()) <= MAX_FILE, "wrong sealed schema")
        stream.seek(0)
        with np.load(stream, allow_pickle=False, max_header_size=4096) as z:
            selected = {k: z[k] for k in keys}
        stream.seek(0)
        require(hashlib.file_digest(stream, "sha256").hexdigest() == sha, "sealed archive changed during read")
    return selected, {"sha256": sha, "arrays_read": list(keys)}


def load_sealed_regis1(history):
    """Read only the named, SHA-pinned k5/regis1 support inputs from the prior CPU probe."""
    root = Path(history).resolve(strict=True)
    cseal = read_bound_json(root, SUPPORT + "cache_seal.json", CACHE_SEAL_SHA)
    sseal = read_bound_json(root, SELECT + "selection_seal.json", SELECT_SEAL_SHA)
    require(cseal["status"] == sseal["status"] == "sealed" and cseal["complete_source_support"] is True
            and cseal["files"]["source_support.npz"] == SOURCE_SHA and sseal["query_labels_read"] is False
            and tuple(sseal["inputs"][k] for k in ("source_support", "bank", "bank_manifest"))
            == (SOURCE_SHA, MEMORY_SHA, MANIFEST_SHA)
            and tuple(sseal["files"][k] for k in ("support_oof.npz", "models.npz")) == (OOF_SHA, MODEL_SHA),
            "sealed authorization does not bind these support arrays")
    src, sr = read_bound_npz(root, SUPPORT + "source_support.npz", SOURCE_SHA,
                             ("row_index", "scene", "point_id", "coord", "prob", "feat"),
                             ("row_index", "scene", "point_id", "prob", "feat"))
    mem, mr = read_bound_npz(root, MEMORY + "control_memory.npz", MEMORY_SHA,
                             ("feat", "coord", "label", "patch", "scene", "point_id"),
                             ("label", "scene", "point_id"))
    oof_keys = ("row_index", "scene", "point_id", "room", "label", "weight", "source_prob")
    oof, oo = read_bound_npz(root, SELECT + "support_oof.npz", OOF_SHA,
                             oof_keys + tuple(f"{a}_{k}" for a in ARMS_ARCHIVED
                                              for k in ("score_l0p01", "score_l0p1", "score_l1", "prob")), oof_keys)
    model, mo = read_bound_npz(root, SELECT + "models.npz", MODEL_SHA,
                               ("W", "zero_B", "zero_lambda_abs", "zero_residual")
                               + tuple(f"{a}_{k}" for a in ARMS_ARCHIVED
                                       for k in ("B", "fitted", "lambda_abs", "residual")), ("linear_B",))
    manifest_doc = read_bound_json(root, MEMORY + "manifest.json", MANIFEST_SHA)
    require(tuple(manifest_doc["class_names"]) == SC200_NAMES, "wrong legacy native taxonomy")
    manifest = manifest_doc["allowed_labels_by_scene"]
    scene = src["scene"].tolist()
    n = len(scene)
    require(n == 7135 and len(set(scene)) == 237 and len(np.unique(oof["room"])) == 191
            and np.array_equal(oof["room"], [s[:9] for s in scene])
            and len(set(zip(scene, src["point_id"].tolist()))) == n
            and np.array_equal(src["row_index"], np.arange(n))
            and all(np.array_equal(src[k], mem[k]) for k in ("scene", "point_id"))
            and all(np.array_equal(src[k], oof[k]) for k in ("scene", "point_id", "row_index"))
            and np.array_equal(src["prob"], oof["source_prob"]) and np.array_equal(mem["label"], oof["label"])
            and all(int(c) in manifest[s] for c, s in zip(mem["label"], scene)), "support authorization/alignment failed")
    bank = SupportBank(src["feat"], mem["label"], oof["room"], src["prob"], 1, 5, MANIFEST_SHA)
    _, idx = np.unique(bank.rooms, return_inverse=True)
    a = row_weights(bank.labels, idx, len(np.unique(idx)))
    archived = model["linear_B"]
    require(archived.shape == (D, K) and archived.dtype == np.float64 and sha_array(archived) == READOUT_SHA
            and np.allclose(a, oof["weight"], rtol=1e-12, atol=0), "sealed original SGCA objective mismatch")
    with cpu_blas():
        fit = solve(*gram_rhs(bank.features, bank.labels, a))
    check = delta(archived, fit.W)
    require(check["fro_relative"] < TOL and abs(fit.ridge - 0.04595928281573329) < 1e-12,
            "sealed W cross-check failed")
    evidence = {"dataset": "ScanNet200", "registration": 1, "shot": 5, "support_only": True,
                "rows": n, "scans": 237, "physical_rooms": 191,
                "source_cache_seal_sha256": CACHE_SEAL_SHA, "selection_seal_sha256": SELECT_SEAL_SHA,
                "training_whitelist_sha256": MANIFEST_SHA, "checkpoint_sha256_from_prior_probe": CHECKPOINT_SHA,
                "allowlisted_original_support_rows_verified": True,
                "artifacts": {"source": sr, "memory": mr, "oof_metadata": oo, "archived_readout": mo},
                "original_readout_crosscheck": {"archived_W_sha256": READOUT_SHA, "W_delta": check, "ridge": fit.ridge}}
    return bank, evidence


def iter_registrations(banks, *, do_e3=True, do_e5=True):
    """Yield (registration, E3 evidence, E5 evidence, readout bank), one supplied bank at a time.

    Each input must be a caller-authorized SupportBank using the same class/feature convention.
    No other registration is located or accessed implicitly. Objects are CPU numpy arrays.
    """
    for bank in banks:
        require(isinstance(bank, SupportBank), "expected SupportBank")
        with cpu_blas():
            e3 = run_e3(bank) if do_e3 else None
            e5, heads = run_e5(bank) if do_e5 else (None, ReadoutBank({}, bank.k))
        yield bank.registration, e3, e5, heads


HOP_ROOT = "/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3"


def module_from_bytes(name, source):
    module = ModuleType(name)
    module.__file__ = name + ".py"
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def matrix_digest(blob):
    return hashlib.sha256(blob).hexdigest()


def hop3d_entries(reader, key):
    root = Path(HOP_ROOT).resolve(strict=True)
    report = reader.hop3d_report(root)
    keys = (tuple(f"{ds}_k5_r{r}" for ds in ("sc200", "scpp") for r in range(1, 6))
            if key == "all" else (key,))
    require(set(keys) <= set(reader.HOP_KEYS), "unexpected HOP3D registration key")

    def load(key):
        data, meta, _ = reader.hop3d_snapshot(root, key, report[key])
        require(meta["role"] == "train_support" and meta["row_alignment_and_whitelist_verified"] is True
                and meta["class_order"] == "base_first_native_local_indices", "unverified native support")
        names = SC200_NAMES if meta["dataset_key"] == "sc200" else SCPP_NAMES
        bank = SupportBank(data["features"], data["labels"], data["rooms"], data["source_prob"],
                           meta["registration"], meta["shot"], meta["support_manifest_sha256"], names)
        # Only aggregate metadata and digests travel back to the client.
        meta["support_npz"] = {k: v for k, v in meta["support_npz"].items() if k != "file"}
        return bank, meta

    return keys, load


def matrix(keys, loader, *, scope, script_sha, reader_sha=None):
    require(sys.flags.isolated and sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "matrix requires -I -B and isolated CPU configuration")
    keys = tuple(keys)
    require(keys and len(set(keys)) == len(keys), "duplicate or empty matrix keys")
    rows = []
    with cpu_blas() as libraries:
        for key in keys:
            started = perf_counter()
            try:
                bank, identity = loader(key)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                rows.append({"key": key, "status": "input_rejected", "error_type": type(exc).__name__,
                             "reason": str(exc)[:240] if isinstance(exc, ValueError) else None})
                print(f"{key}: input_rejected ({type(exc).__name__})", file=sys.stderr, flush=True)
                continue
            load_seconds = perf_counter() - started
            _, e3, e5, heads = next(iter_registrations((bank,)))
            cases = len(e5.get("conditions", ()))
            require(len(heads.heads) == 4 * cases and all(h.W.shape == (D, bank.k) for h in heads.heads.values()),
                    "matrix readouts do not have the native feature/class axes")
            row = {"key": key, "status": "complete" if e3["status"] == e5["status"] == "completed" else "partial",
                   "native_classes": bank.k, "n": len(bank.labels), "authorization": identity,
                   "readout_head_count_in_memory_only": len(heads.heads), "load_and_verify_seconds": load_seconds,
                   "wall_seconds": perf_counter() - started, "E3": e3, "E5": e5}
            rows.append(row)
            print(f"{key}: E3={e3['status']} E5={e5['status']} ({row['wall_seconds']:.1f} s)", file=sys.stderr, flush=True)
            del bank, heads
    return {"schema": "HCIS_FedFold3D_E35_cpu_matrix_v2", "scope": scope,
            "status": "complete" if all(r["status"] == "complete" for r in rows) else "partial",
            "runtime": {"script_sha256": script_sha, "shared_support_reader_sha256": reader_sha,
                        "isolated": bool(sys.flags.isolated), "no_bytecode": sys.dont_write_bytecode,
                        "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"], "blas": libraries,
                        "serial_registrations": True, "python": sys.version.split()[0], "numpy": np.__version__},
            "privacy": {"query_or_checkpoint_accessed": False, "raw_points_features_models_persisted": False,
                        "only_support_manifest_and_row_alignment_verification": True},
            "keys_in_run_order": list(keys), "rows": rows}


def write_matrix(out, evidence):
    require(out.suffix == ".json" and not out.exists(), "matrix JSON must be new")
    data = json.dumps(evidence, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"
    with out.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(data)
    print(f"matrix: {evidence['status']} -> {out.name}", flush=True)


def remote_hop_matrix(here, key):
    # Transfer code through stdin; no remote worktree or data copies are needed.
    code = (here / "elastic_robust.py").read_bytes()
    reader = (here / "fed_baselines.py").read_bytes()
    src_sha, loader_sha = matrix_digest(code), matrix_digest(reader)
    bootstrap = (
        "import sys, json, types, hashlib\n"
        "def inject(name, blob, sha):\n"
        "    assert hashlib.sha256(blob).hexdigest() == sha\n"
        "    m = types.ModuleType(name); m.__file__ = name + '.py'; sys.modules[name] = m\n"
        "    exec(compile(blob, m.__file__, 'exec'), m.__dict__); return m\n"
        f"a = inject('elastic_robust', {code!r}, {src_sha!r})\n"
        f"b = inject('fed_baselines', {reader!r}, {loader_sha!r})\n"
        f"keys, load = a.hop3d_entries(b, {key!r})\n"
        f"z = a.matrix(keys, load, scope='remote_hop3d_k5', script_sha={src_sha!r}, reader_sha={loader_sha!r})\n"
        "print(json.dumps(z, ensure_ascii=True, allow_nan=False, separators=(',', ':')), flush=True)\n"
    ).encode("ascii")
    limits = " ".join(f"{var}={THREADS}" for var in THREAD_VARS)
    completed = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o",
                                "ServerAliveInterval=15", "a800",
                                f"nice -n 10 env CUDA_VISIBLE_DEVICES= {limits} python -I -B -"],
                               input=bootstrap, stdout=subprocess.PIPE, check=True)
    require(len(completed.stdout) <= 16 * 1024**2, "remote matrix exceeded result bound")
    record = json.loads(completed.stdout)
    require(record["runtime"]["script_sha256"] == src_sha
            and record["runtime"]["shared_support_reader_sha256"] == loader_sha,
            "remote matrix does not attest the dispatched script pair")
    return record


def emit(out, stage, raw, inputs, libraries):
    record = {"schema": f"HCIS_FedFold3D_{stage}_raw_v1", "input": inputs,
              "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "blas": libraries,
                          "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          "isolated": bool(sys.flags.isolated), "no_bytecode": sys.dont_write_bytecode,
                          "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                          "requested_BLAS_threads": THREADS},
              "privacy": {"query_data_or_ground_truth_read": False, "checkpoint_read_or_written": False,
                          "point_data_room_ids_or_raw_statistics_persisted": False,
                          "original_artifacts_modified": False}, stage: raw}
    text = json.dumps(record, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    with out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"{stage}: {raw['status']} -> {out.name}", flush=True)


def main():
    here = Path(__file__).resolve().parent
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--history", type=Path, default=here.parents[2] / "工作二_TTA" / "实验记录")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--e3-only", action="store_true")
    group.add_argument("--e5-only", action="store_true")
    group.add_argument("--matrix-local-regis1", action="store_true")
    group.add_argument("--matrix-local-dual", action="store_true")
    group.add_argument("--matrix-hop3d-remote", action="store_true")
    cli.add_argument("--hop3d-key", default="all", choices=("all",) + tuple(
        f"{ds}_k5_r{r}" for ds in ("sc200", "scpp") for r in range(1, 6)))
    args = cli.parse_args()
    if args.matrix_local_regis1:
        out = here / "e35_dual_sc200_k5_r1_mtx.json"
        require(not out.exists(), "refusing to overwrite an existing matrix")
        z = matrix(("sc200_k5_r1",), lambda _: load_sealed_regis1(args.history),
                   scope="local_dual_teacher_archive", script_sha=matrix_digest(Path(__file__).read_bytes()))
        write_matrix(out, z)
        return
    if args.matrix_local_dual:
        out = here / "e35_dual_sc200_k5_r2r5_mtx.json"
        require(not out.exists(), "refusing to overwrite an existing matrix")
        loader_code = (here / "fed_baselines.py").read_bytes()
        reader = module_from_bytes("fed_baselines", loader_code)
        history = args.history.resolve(strict=True)

        def load_dual(key):
            data, meta, _ = reader.dual_teacher_snapshot(history, int(key.rsplit("r", 1)[1]))
            require(meta["role"] == "train_support" and meta["row_alignment_and_whitelist_verified"] is True
                    and meta["class_order"] == "base_first_native_local_indices", "unverified native support")
            meta["files"] = {role: {k: v for k, v in file.items() if k != "file"}
                             for role, file in meta["files"].items()}
            return (SupportBank(data["features"], data["labels"], data["rooms"], data["source_prob"],
                                meta["registration"], meta["shot"], meta["whitelist_sha256"], SC200_NAMES), meta)

        z = matrix((f"sc200_k5_r{r}" for r in range(2, 6)), load_dual, scope="local_dual_teacher_archives",
                   script_sha=matrix_digest(Path(__file__).read_bytes()), reader_sha=matrix_digest(loader_code))
        write_matrix(out, z)
        return
    if args.matrix_hop3d_remote:
        suffix = "k5" if args.hop3d_key == "all" else args.hop3d_key
        out = here / f"e35_hop3d_{suffix}_mtx.json"
        require(not out.exists(), "refusing to overwrite an existing matrix")
        write_matrix(out, remote_hop_matrix(here, args.hop3d_key))
        return
    paths = {stage: here / f"{stage.lower()}_real.json" for stage, skip in (("E3", args.e5_only), ("E5", args.e3_only))
             if not skip}
    require(all(not p.exists() for p in paths.values()), "refusing to overwrite existing evidence")
    bank, inputs = load_sealed_regis1(args.history)
    with cpu_blas() as libraries:
        if "E3" in paths:
            emit(paths["E3"], "E3", run_e3(bank), inputs, libraries)
        if "E5" in paths:
            raw, heads = run_e5(bank)
            if len(heads.heads):
                # Smoke the inference-only interface without accessing any query artifact.
                pair = np.concatenate((bank.features[:2], np.zeros((1, D))))
                source = bank.p0[:3]
                predictions = list(heads.predict_all(pair, source))
                require(len(predictions) == 1 + 4 * (2 * len(E5_RATES) + 1)
                        and all(np.array_equal(p[-1], source[-1]) for _, p in predictions)
                        and all(np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-5) for _, p in predictions),
                        "readout smoke: shape, normalization or invalid feature fallback mismatch")
                raw["readout_api_smoke"] = {"completed": True, "arms_including_source": len(predictions),
                                             "input": "small authorized support slice with one zero-feature test row",
                                             "no_query_inputs_or_outputs": True}
            emit(paths["E5"], "E5", raw, inputs, libraries)


if __name__ == "__main__":
    main()
