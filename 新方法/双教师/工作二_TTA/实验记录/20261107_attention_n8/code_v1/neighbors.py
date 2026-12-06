#!/usr/bin/env python3
"""N8 CPU exact geometry neighborhoods; no model, feature or label access.

Rows are fragment token identities, not scene raw-point identities.  window_ids
contains the source's ordered padded token rows; query_window assigns each token
to its original query window.  Padding is deduplicated only for this geometry
control.  Source replay and Q/K/V tensors are outside this module.
"""
import hashlib
from numbers import Integral
import time

import numpy as np
import scipy
from scipy.spatial import cKDTree


MAX_K = 64
QUERY_CHUNK = 512
MAX_CHUNK_CANDIDATES = 2097152
WORKERS = 4
LEAFSIZE = 16


class BudgetError(RuntimeError):
    """A complete candidate chunk exceeds the frozen allocation budget."""


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(name + " must be an integer")
    return int(value)


def _windows(window_ids, query_window):
    assignment = np.asarray(query_window)
    if assignment.ndim != 1 or assignment.dtype.kind not in "iu":
        raise ValueError("query_window must be a one-dimensional integer array")
    n = len(assignment)
    if n == 0 or n > np.iinfo(np.int32).max:
        raise ValueError("nonempty fragment fitting int32 token indices required")
    assignment = np.array(assignment, dtype=np.int64, order="C", copy=True)
    ordered = list(window_ids)
    if not ordered or np.any(assignment < 0) or np.any(assignment >= len(ordered)):
        raise ValueError("query_window contains an invalid window index")
    members = []
    padded_sizes = []
    for number, value in enumerate(ordered):
        rows = np.asarray(value)
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or rows.size == 0:
            raise ValueError("each actual window must contain integer token indices")
        if np.any(rows < 0) or np.any(rows >= n):
            raise ValueError("window token index out of range")
        unique = np.unique(rows.astype(np.int64, copy=False))
        queries = np.flatnonzero(assignment == number)
        if not np.all(np.isin(queries, unique)):
            raise ValueError("query token missing from its original actual window")
        members.append(unique)
        padded_sizes.append(int(rows.size))
    return assignment, members, padded_sizes


def common_k(window_ids, query_window, max_k=64):
    """Return min(64, minimum actual-window distinct-token count)."""
    if _integer(max_k, "max_k") != MAX_K:
        raise ValueError("N8 max_k is frozen at 64")
    _, members, _ = _windows(window_ids, query_window)
    return min(MAX_K, min(len(value) for value in members))


def geometry_shuffle_seed(scene, fragment_index):
    """Frozen UTF-8 SHA256 seed, first eight bytes interpreted big endian."""
    index = _integer(fragment_index, "fragment_index")
    if not isinstance(scene, str) or not scene or index < 0:
        raise ValueError("nonempty scene and nonnegative fragment_index required")
    text = "20261107|N8|geometry_shuffle|%s|%d" % (scene, index)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def sattolo_permutation(n, seed):
    """Fixed PCG64 Sattolo cycle; N=1 is the recorded identity exception."""
    n = _integer(n, "n")
    seed = _integer(seed, "seed")
    if n < 1:
        raise ValueError("Sattolo requires N>=1")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    if n == 1:
        return np.array([0], dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    permutation = np.arange(n, dtype=np.int64)
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))
        permutation[i], permutation[j] = permutation[j], permutation[i]
    return permutation


def _candidate_budget(total, stage):
    if total > MAX_CHUNK_CANDIDATES:
        raise BudgetError("%s: chunk candidate count %d exceeds budget %d" %
                          (stage, total, MAX_CHUNK_CANDIDATES))


def _counts_fraction(count, total):
    return float(count / total) if total else 0.0


def _cross_window_diagnostics(neighbors, assignment, members):
    # A tail key can belong to another original query window while still being
    # an actual member of this source window.  These two statistics differ.
    label_cross = 0
    outside_actual = 0
    for number, actual in enumerate(members):
        queries = np.flatnonzero(assignment == number)
        for start in range(0, len(queries), QUERY_CHUNK):
            selected = queries[start:start + QUERY_CHUNK]
            keys = neighbors[selected]
            label_cross += int(np.count_nonzero(
                assignment[keys] != assignment[selected, None]))
            outside_actual += int(np.count_nonzero(~np.isin(keys, actual)))
    n, k = neighbors.shape
    return dict(
        cross_window_count=label_cross,
        cross_window_fraction=_counts_fraction(label_cross, n * k),
        cross_window_fraction_without_self=_counts_fraction(label_cross, n * (k - 1)),
        not_in_actual_window_count=outside_actual,
        not_in_actual_window_fraction=_counts_fraction(outside_actual, n * k),
        not_in_actual_window_fraction_without_self=_counts_fraction(outside_actual, n * (k - 1)),
        cross_window_definition="query_window[neighbor] != query_window[query]",
        not_in_actual_window_definition="neighbor not in unique(window_ids[query_window[query]])",
        fraction_denominator_includes_self=True,
    )


def build_neighbors(coords, window_ids, query_window, *, scope="global", seed=None, k=None):
    """Build int32[N, commonK] neighbors and JSON-compatible diagnostics.

    Column zero is always the query token.  The remaining distinct token rows
    are ordered by (float64 squared distance, original fragment token index).
    scope='window' uses the deduplicated actual members of that query's window;
    scope='global' uses every fragment token.  seed applies coords[pi] only,
    where pi is a local PCG64 Sattolo cycle; identities/windows remain fixed.

    This API accepts one fragment (batch size one), with token indices 0..N-1.
    No truncation, approximation or alternative-neighbor fallback is used.
    """
    started = time.perf_counter()
    if scope not in ("global", "window"):
        raise ValueError("scope must be global or window")
    assignment, members, padded_sizes = _windows(window_ids, query_window)
    n = len(assignment)
    effective_k = min(MAX_K, min(len(value) for value in members))
    if k is not None and _integer(k, "k") != effective_k:
        raise ValueError("k must equal the common effectiveK for all geometry branches")
    source = np.asarray(coords)
    if source.ndim != 2 or source.shape != (n, 3) or source.dtype.kind not in "fiu":
        raise ValueError("coords must be a real numeric [N,3] array")
    geometry = np.array(source, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(geometry)):
        raise ValueError("coords must be finite")
    shuffle_started = time.perf_counter()
    shuffle = None
    if seed is not None:
        permutation = sattolo_permutation(n, seed)
        geometry = np.ascontiguousarray(geometry[permutation])
        shuffle = dict(
            seed=int(seed), algorithm="Sattolo", bit_generator="PCG64",
            singleton_identity=n == 1,
            mapping="geometry[token] = float64_coords[permutation[token]]",
            mapping_sha256=hashlib.sha256(permutation.tobytes()).hexdigest(),
        )
    shuffle_seconds = time.perf_counter() - shuffle_started
    geometry.setflags(write=False)
    neighbors = np.empty((n, effective_k), dtype=np.int32)
    assigned = np.zeros(n, dtype=bool)
    counters = dict(
        tree_count=0, query_chunks=0, query_points=0,
        probe_candidate_total=0, ball_candidate_total=0, candidate_total=0,
        max_ball_candidates_per_chunk=0, max_candidates_per_chunk=0,
        max_candidates_per_query=0, probe_missing_from_ball_total=0,
        self_added_to_candidates=0, equal_distance_queries=0,
        boundary_tie_queries=0, coincident_queries=0,
    )
    timings = dict(tree_build_seconds=0.0, query_seconds=0.0,
                   candidate_seconds=0.0, sort_seconds=0.0)
    groups = ([(np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64))]
              if scope == "global" else
              [(value, np.flatnonzero(assignment == number))
               for number, value in enumerate(members)])
    for reference_ids, query_ids in groups:
        if len(query_ids) == 0:
            continue
        ref_coords = np.ascontiguousarray(geometry[reference_ids])
        ref_coords.setflags(write=False)
        clock = time.perf_counter()
        tree = cKDTree(ref_coords, leafsize=LEAFSIZE, compact_nodes=True,
                       copy_data=False, balanced_tree=True, boxsize=None)
        timings["tree_build_seconds"] += time.perf_counter() - clock
        counters["tree_count"] += 1
        probe_k = min(effective_k + 1, len(reference_ids))
        for start in range(0, len(query_ids), QUERY_CHUNK):
            selected = query_ids[start:start + QUERY_CHUNK]
            query_coords = geometry[selected]
            clock = time.perf_counter()
            distances, probe = tree.query(query_coords, k=probe_k, eps=0,
                                           p=2, workers=WORKERS)
            timings["query_seconds"] += time.perf_counter() - clock
            distances = np.asarray(distances).reshape(len(selected), probe_k)
            probe = np.asarray(probe).reshape(len(selected), probe_k)
            if (not np.all(np.isfinite(distances)) or np.any(probe < 0)
                    or np.any(probe >= len(reference_ids))):
                raise ValueError("exact tree query returned nonfinite or missing neighbors")
            radii = np.nextafter(distances[:, -1], np.inf)
            if not np.all(np.isfinite(radii)):
                raise ValueError("nonfinite expanded boundary radius")
            clock = time.perf_counter()
            lengths = np.asarray(tree.query_ball_point(
                query_coords, radii, p=2, eps=0, workers=WORKERS,
                return_length=True), dtype=np.int64).reshape(len(selected))
            ball_total = int(lengths.sum())
            _candidate_budget(ball_total, "ball preallocation")
            balls = tree.query_ball_point(
                query_coords, radii, p=2, eps=0, workers=WORKERS,
                return_sorted=False)
            counters["max_ball_candidates_per_chunk"] = max(
                counters["max_ball_candidates_per_chunk"], ball_total)
            counters["ball_candidate_total"] += ball_total
            counters["probe_candidate_total"] += int(probe.size)
            candidates = []
            chunk_total = 0
            for row, query in enumerate(selected):
                ball = np.asarray(balls[row], dtype=np.int64)
                if (len(ball) != lengths[row] or np.any(ball < 0)
                        or np.any(ball >= len(reference_ids))):
                    raise ValueError("ball candidate count or tree row index mismatch")
                missing = int(np.count_nonzero(~np.isin(probe[row], ball)))
                counters["probe_missing_from_ball_total"] += missing
                if missing:
                    raise ValueError("incomplete boundary ball: initial probe missing from ball")
                local = np.union1d(ball, probe[row])
                token_ids = reference_ids[local]
                if not np.any(token_ids == query):
                    counters["self_added_to_candidates"] += 1
                    token_ids = np.union1d(token_ids, np.array([query], dtype=np.int64))
                if (len(token_ids) < effective_k
                        or not np.all(np.isin(reference_ids[probe[row]], token_ids))):
                    raise ValueError("incomplete candidate union")
                chunk_total += len(token_ids)
                _candidate_budget(chunk_total, "candidate union")
                counters["max_candidates_per_query"] = max(
                    counters["max_candidates_per_query"], len(token_ids))
                candidates.append(token_ids)
            timings["candidate_seconds"] += time.perf_counter() - clock
            counters["candidate_total"] += chunk_total
            counters["max_candidates_per_chunk"] = max(
                counters["max_candidates_per_chunk"], chunk_total)
            clock = time.perf_counter()
            for query, token_ids in zip(selected, candidates):
                others = token_ids[token_ids != query]
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        delta = geometry[others] - geometry[query]
                        distance2 = np.sum(delta * delta, axis=1, dtype=np.float64)
                except FloatingPointError as error:
                    raise ValueError("nonfinite float64 squared distance") from error
                if not np.all(np.isfinite(distance2)):
                    raise ValueError("nonfinite float64 squared distance")
                order = np.lexsort((others, distance2))
                sorted_d2 = distance2[order]
                if len(sorted_d2) > 1 and np.any(sorted_d2[1:] == sorted_d2[:-1]):
                    counters["equal_distance_queries"] += 1
                if np.any(sorted_d2 == 0):
                    counters["coincident_queries"] += 1
                keep = effective_k - 1
                if (keep > 0 and len(sorted_d2) > keep
                        and sorted_d2[keep - 1] == sorted_d2[keep]):
                    counters["boundary_tie_queries"] += 1
                if assigned[query]:
                    raise ValueError("query token assigned twice")
                neighbors[query, 0] = query
                neighbors[query, 1:] = others[order[:keep]]
                assigned[query] = True
            timings["sort_seconds"] += time.perf_counter() - clock
            counters["query_chunks"] += 1
            counters["query_points"] += len(selected)
        del tree
    if not np.all(assigned):
        raise ValueError("not every fragment token received neighbors")
    diagnostics = dict(
        schema_version=1, scope=scope, batch_size=1, points=n,
        requested_k=MAX_K, effective_k=effective_k, degree_includes_self=True,
        self_column=0, ordering="self, then (float64 distance_squared, original_token_index)",
        input_coord_dtype=str(source.dtype), coordinate_dtype="float64",
        coordinates_copied=True, coordinates_shuffled=seed is not None,
        shuffle=shuffle, shuffle_seconds=shuffle_seconds,
        numpy_version=np.__version__, scipy_version=scipy.__version__,
        workers=WORKERS, eps=0, p=2, leafsize=LEAFSIZE,
        balanced_tree=True, compact_nodes=True, query_chunk=QUERY_CHUNK,
        max_chunk_candidates=MAX_CHUNK_CANDIDATES,
        window_count=len(members), padded_window_sizes=padded_sizes,
        actual_window_sizes=[len(value) for value in members],
        candidate_boundary="nextafter(probe distance, +inf), ball union probe union self",
        probe_rank="min(effective_k + 1, reference_count)",
        boundary_tie_definition="equal distances straddling the nonself K-1 cutoff",
    )
    diagnostics.update(counters)
    diagnostics.update(timings)
    diagnostics.update(_cross_window_diagnostics(neighbors, assignment, members))
    diagnostics["build_seconds"] = time.perf_counter() - started
    return neighbors, diagnostics
