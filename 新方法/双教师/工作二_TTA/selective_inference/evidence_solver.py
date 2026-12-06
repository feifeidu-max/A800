"""Pointwise support evidence and bounded residual decoding; no model or GT input.

Library API (no experiment CLI):
    evidence = compute_evidence(feature, prob, memory)
    result = decode(prob, evidence, eta=0.5, tau=0.0, sigma=frozen_sigma)
    matched = apply_change_quota(result['predictions'], evidence['arrays']['baseline'],
                                 result['score_for_quota'], 0.01, point_id=raw_ids)

Only compute_evidence's chunked cosine may run on CUDA. CPU needs NumPy only.
All inputs remain unchanged. Physical rooms are sceneXXXX, including all scans.
Q25 uses NumPy's default linear interpolation: it is a robust summary, NOT a
confidence bound; different rooms are NOT assumed statistically independent.
Sigma is supplied already frozen by the runner, never estimated here. The plan's
8-class development-fold fitting and its four eta/tau settings belong to the
runner. No support sampling, budget expansion, old arms or model updates occur.
"""
import math
import re
import time
from decimal import Decimal

import numpy as np


NUM_CLASSES = 57
NUM_BASE = 12
TOP_K = 6
EPSILON = 1e-8
CAP = math.log(3.0)
MODES = ('bilateral', 'unilateral', 'mean_margin', 'source_only')
_MEMORY_FIELDS = ('feat', 'coord', 'label', 'scene', 'point_id', 'patch')
_SCENE = re.compile(r'(scene[0-9]{4})(_[0-9]{2})?(?:(?:__|[_-])chunk[_-]?[0-9]+)?')


def _real_array(value, name, ndim):
    if (not isinstance(value, np.ndarray) or value.ndim != ndim
            or value.dtype.kind not in 'fiu' or not np.isfinite(value).all()):
        raise ValueError(name + ' must be a finite real numpy array of ndim=%d' % ndim)
    return value


def _probability(prob):
    _real_array(prob, 'prob', 2)
    if (prob.shape[1] != NUM_CLASSES or np.any(prob < 0) or np.any(prob > 1)
            or not np.allclose(prob.sum(axis=1, dtype=np.float64), 1.0,
                               rtol=1e-5, atol=1e-6)):
        raise ValueError('prob must contain normalized probabilities with 57 columns')


def _scalar(value, name, positive=False):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(name + ' must be a real scalar')
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(name + ' must be a real scalar') from error
    if not np.isfinite(out) or (out <= 0 if positive else out < 0):
        raise ValueError(name + ' must be finite and ' + ('positive' if positive else 'nonnegative'))
    return out


def _normalize_copy(feature):
    # Scaling before the norm also handles finite, unusually large input values.
    out = np.array(feature, dtype=np.float64, copy=True)
    scale = np.max(np.abs(out), axis=1, keepdims=True)
    out /= np.where(scale > 0, scale, 1.0)
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    out /= np.where(norm > 0, norm, 1.0)
    return np.asarray(out, dtype=np.float32)


def _prepare_memory(memory, dim):
    if any(key not in memory for key in _MEMORY_FIELDS):
        raise ValueError('memory requires feat/coord/label/scene/point_id/patch')
    for key in _MEMORY_FIELDS:
        if not isinstance(memory[key], np.ndarray):
            raise ValueError('memory fields must be numpy arrays')
    feat = _real_array(memory['feat'], 'memory feat', 2)
    coord = _real_array(memory['coord'], 'memory coord', 2)
    m = len(feat)
    if feat.shape != (m, dim) or coord.shape != (m, 3):
        raise ValueError('memory feature/coordinate shape mismatch')
    if any(memory[key].shape != (m,) for key in _MEMORY_FIELDS[2:]):
        raise ValueError('memory scalar fields must have shape [M]')
    labels, point_ids = memory['label'], memory['point_id']
    if (labels.dtype.kind not in 'iu' or np.any(labels >= NUM_CLASSES)
            or np.any(labels < 0) or point_ids.dtype.kind not in 'iu'
            or np.any(point_ids < 0)):
        raise ValueError('invalid support labels or original point IDs')
    if memory['scene'].dtype.kind not in 'US':
        raise ValueError('scene must contain ScanNet scene strings')
    scans, rooms = [], []
    for value in memory['scene'].astype(str):
        name = value.replace('\\', '/').rstrip('/').rsplit('/', 1)[-1]
        match = _SCENE.fullmatch(name)
        if match is None:
            raise ValueError('unrecognized physical-room identity: ' + name)
        rooms.append(match.group(1))
        scans.append(match.group(1) + (match.group(2) or ''))
    scans, rooms = np.asarray(scans, dtype='U12'), np.asarray(rooms, dtype='U9')
    # Raw identity is (scan, point_id), NOT (physical room, point_id): raw row IDs
    # from separate scans are not interchangeable. Patches do not add nodes.
    keys = np.rec.fromarrays([scans, point_ids], names='scan,point')
    _, unique, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if len(unique) != m:
        representative = unique[inverse]
        if (not np.array_equal(labels, labels[representative])
                or not np.array_equal(feat, feat[representative])
                or not np.array_equal(coord, coord[representative])):
            raise ValueError('conflicting values for the same support scan/point_id')
    groups = {}
    for row in unique:
        groups.setdefault((int(labels[row]), str(rooms[row])), []).append(int(row))
    group_keys = sorted(groups)
    order = np.asarray([row for key in group_keys for row in groups[key]], dtype=np.int64)
    group_ids = np.repeat(np.arange(len(group_keys), dtype=np.int64),
                          [len(groups[key]) for key in group_keys])
    counts = np.bincount([key[0] for key in group_keys], minlength=NUM_CLASSES).astype(np.int32)
    offsets = np.r_[0, np.cumsum(counts)]
    info = {
        'memory_input_rows': int(m), 'unique_support_nodes': int(len(unique)),
        'retrieved_support_nodes': int(len(order)),
        'duplicate_rows_removed': int(m - len(unique)),
        'class_unique_nodes': np.bincount(labels[unique].astype(np.int64),
                                         minlength=NUM_CLASSES).tolist(),
        'class_room_counts': counts.tolist(),
        'missing_classes': np.flatnonzero(counts == 0).tolist(),
        'physical_rooms': sorted(set(rooms.tolist())),
        'support_scans': sorted(set(scans.tolist())),
    }
    return _normalize_copy(feat[order]), group_ids, counts, offsets, info


def compute_evidence(feature, prob, memory, device='cpu', batch_size=2048,
                     *, include_class_scores=True):
    """Return {'arrays': numpy arrays, 'metadata': strict-JSON-safe dict}.

    Arrays: candidate_classes[N,6] int64; bilateral/unilateral/mean_margin[N,6]
    float32; baseline[N] int64; candidate_room_counts[N,6] int32; available[N,6]
    bool; optionally class_scores[N,57] float32 (default on for D1).
    Candidates rank by the float32 mean of physical-room maxima, then class ID.
    Replace slot 5 with the source argmax if absent. Scores are still computed
    with one room; available requires BOTH source and candidate to have >=2.
    Missing support is explicit in metadata: class/unilateral/margin/bilateral
    scores needing missing support are -inf, with source self-differences zero.
    No N x 57 x rooms tensor is cached; room scores exist for one query batch.
    Empty memory gives an exact no-change fallback through decode.
    """
    started = time.perf_counter()
    if (isinstance(batch_size, (bool, np.bool_))
            or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
        raise ValueError('batch_size must be a positive integer')
    if not isinstance(include_class_scores, (bool, np.bool_)):
        raise ValueError('include_class_scores must be boolean')
    if not isinstance(device, str) or re.fullmatch(r'cpu|cuda(?::[0-9]+)?', device) is None:
        raise ValueError('device must be cpu or cuda[:index]')
    _probability(prob)
    _real_array(feature, 'feature', 2)
    n, dim = feature.shape
    if len(prob) != n or dim < 1:
        raise ValueError('feature and prob rows must match, with a positive feature dimension')
    torch, dev = None, None
    if device != 'cpu':
        import torch
        dev = torch.device(device)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; explicitly use device="cpu"')
        # Synchronize at the public-call boundaries; total includes allocations,
        # transfers, aggregation and these waits, not merely kernel time.
        torch.cuda.synchronize(dev)
    support, group_ids, room_counts, offsets, metadata = _prepare_memory(memory, dim)
    baseline = prob.argmax(axis=1).astype(np.int64)
    arrays = {
        'candidate_classes': np.empty((n, TOP_K), dtype=np.int64),
        'bilateral': np.full((n, TOP_K), -np.inf, dtype=np.float32),
        'unilateral': np.full((n, TOP_K), -np.inf, dtype=np.float32),
        'mean_margin': np.full((n, TOP_K), -np.inf, dtype=np.float32),
        'baseline': baseline,
        'candidate_room_counts': np.empty((n, TOP_K), dtype=np.int32),
        'available': np.empty((n, TOP_K), dtype=np.bool_),
    }
    if include_class_scores:
        arrays['class_scores'] = np.full((n, NUM_CLASSES), -np.inf, dtype=np.float32)
    gpu_support = torch.as_tensor(support, device=dev) if torch is not None else None
    prepare_s = time.perf_counter() - started
    cosine_s, aggregation_s, normalization_s = 0.0, 0.0, 0.0
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        t = time.perf_counter()
        query = _normalize_copy(feature[start:end])
        normalization_s += time.perf_counter() - t
        t = time.perf_counter()
        room_values = np.full((end - start, int(offsets[-1])), -np.inf, dtype=np.float32)
        aggregation_s += time.perf_counter() - t
        t = time.perf_counter()
        gpu_query = torch.as_tensor(query, device=dev) if torch is not None else None
        cosine_s += time.perf_counter() - t
        for lo in range(0, len(support), batch_size):
            hi = min(len(support), lo + batch_size)
            t = time.perf_counter()
            if torch is None:
                sim = query @ support[lo:hi].T
            else:
                with torch.no_grad(), torch.autocast(device_type='cuda', enabled=False):
                    sim = (gpu_query @ gpu_support[lo:hi].T).cpu().numpy()
            np.clip(sim, -1.0, 1.0, out=sim)
            cosine_s += time.perf_counter() - t
            t = time.perf_counter()
            cuts = np.r_[0, np.flatnonzero(np.diff(group_ids[lo:hi])) + 1]
            ids = group_ids[lo:hi][cuts]
            room_values[:, ids] = np.maximum(room_values[:, ids],
                                             np.maximum.reduceat(sim, cuts, axis=1))
            aggregation_s += time.perf_counter() - t
        t = time.perf_counter()
        means = np.full((end - start, NUM_CLASSES), -np.inf, dtype=np.float64)
        single = np.full_like(means, -np.inf, dtype=np.float32)
        for c in np.flatnonzero(room_counts):
            values = room_values[:, offsets[c]:offsets[c + 1]]
            means[:, c] = values.mean(axis=1, dtype=np.float64)
            single[:, c] = np.quantile(values, 0.25, axis=1)
        class_scores = means.astype(np.float32)
        candidates = np.argsort(-class_scores, axis=1, kind='stable')[:, :TOP_K].copy()
        source = baseline[start:end]
        force = ~np.any(candidates == source[:, None], axis=1)
        candidates[force, -1] = source[force]
        rows = np.arange(end - start)
        arrays['candidate_classes'][start:end] = candidates
        arrays['candidate_room_counts'][start:end] = room_counts[candidates]
        arrays['available'][start:end] = ((room_counts[candidates] >= 2)
                                         & (room_counts[source, None] >= 2))
        arrays['unilateral'][start:end] = single[rows[:, None], candidates]
        if include_class_scores:
            arrays['class_scores'][start:end] = class_scores
        bilateral = arrays['bilateral'][start:end]
        margin = arrays['mean_margin'][start:end]
        for a in np.unique(source):
            source_rows = np.flatnonzero(source == a)
            for slot in range(TOP_K):
                for b in np.unique(candidates[source_rows, slot]):
                    selected = source_rows[candidates[source_rows, slot] == b]
                    if a == b:
                        bilateral[selected, slot] = 0.0
                        margin[selected, slot] = 0.0
                    elif room_counts[a] and room_counts[b]:
                        va = room_values[selected, offsets[a]:offsets[a + 1]].astype(np.float64)
                        vb = room_values[selected, offsets[b]:offsets[b + 1]].astype(np.float64)
                        differences = (vb[:, :, None] - va[:, None, :]).reshape(len(selected), -1)
                        bilateral[selected, slot] = np.quantile(differences, 0.25, axis=1)
                        margin[selected, slot] = means[selected, b] - means[selected, a]
        aggregation_s += time.perf_counter() - t
    metadata.update({
        'format_version': 1, 'num_classes': NUM_CLASSES, 'num_base': NUM_BASE,
        'query_points': int(n), 'feature_dim': int(dim), 'top_k': TOP_K,
        'candidate_rule': 'mean_of_physical_room_maxima_desc_then_class_id;force_source_replace_last',
        'room_rule': 'sceneXXXX_all_scans_merged',
        'quantile': 0.25, 'quantile_interpolation': 'linear',
        'quantile_is_confidence_bound': False, 'rooms_assumed_independent': False,
        'available_rule': 'source_and_candidate_room_counts_at_least_2',
        'class_scores_included': bool(include_class_scores),
        'device': device, 'backend': 'numpy_cpu' if torch is None else 'torch_cuda_cosine_numpy_cpu',
        'batch_size': int(batch_size), 'cosine_pairs': int(n * len(support)),
        'candidate_class_occurrences': np.bincount(arrays['candidate_classes'].ravel(),
                                                   minlength=NUM_CLASSES).tolist(),
        'timings': {'prepare_s': prepare_s, 'query_normalization_s': normalization_s,
                    'cosine_s': cosine_s, 'aggregation_s': aggregation_s},
        'timing_scope': 'complete_call_including_validation_allocations_transfers_and_aggregation',
        'resource_measurement': 'runner',
    })
    result = {'arrays': arrays, 'metadata': metadata}
    if torch is not None:
        torch.cuda.synchronize(dev)
    metadata['timings']['total_s'] = time.perf_counter() - started
    return result


def _evidence_arrays(evidence, prob):
    if not isinstance(evidence, dict) or set(evidence) != {'arrays', 'metadata'}:
        raise ValueError('expected evidence arrays/metadata wrapper')
    arrays, meta = evidence['arrays'], evidence['metadata']
    if (meta.get('format_version') != 1 or meta.get('num_classes') != NUM_CLASSES
            or meta.get('num_base') != NUM_BASE):
        raise ValueError('unknown evidence format or class space')
    n = len(prob)
    dtypes = {'candidate_classes': np.int64, 'baseline': np.int64,
              'bilateral': np.float32, 'unilateral': np.float32, 'mean_margin': np.float32,
              'candidate_room_counts': np.int32, 'available': np.bool_}
    for key, dtype in dtypes.items():
        value = arrays.get(key)
        shape = (n,) if key == 'baseline' else (n, TOP_K)
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
            raise ValueError('invalid evidence array: ' + key)
    candidates, baseline = arrays['candidate_classes'], arrays['baseline']
    if (np.any(candidates < 0) or np.any(candidates >= NUM_CLASSES)
            or np.any(np.diff(np.sort(candidates, axis=1), axis=1) == 0)
            or not np.array_equal(baseline, prob.argmax(axis=1))
            or not np.all(np.any(candidates == baseline[:, None], axis=1))):
        raise ValueError('candidates must be six distinct classes including the current source argmax')
    counts = np.asarray(meta.get('class_room_counts'))
    if counts.shape != (NUM_CLASSES,) or counts.dtype.kind not in 'iu' or np.any(counts < 0):
        raise ValueError('missing or invalid class room counts')
    if meta.get('missing_classes') != np.flatnonzero(counts == 0).tolist():
        raise ValueError('missing classes must be declared explicitly')
    available = (counts[candidates] >= 2) & (counts[baseline, None] >= 2)
    if (not np.array_equal(counts[candidates], arrays['candidate_room_counts'])
            or not np.array_equal(available, arrays['available'])):
        raise ValueError('inconsistent candidate room availability')
    for key in ('bilateral', 'unilateral', 'mean_margin'):
        values = arrays[key]
        missing = counts[candidates] == 0
        if key != 'unilateral':
            missing = (missing | (counts[baseline, None] == 0)) & (candidates != baseline[:, None])
        if (not np.isfinite(values[~missing]).all() or not np.isneginf(values[missing]).all()):
            raise ValueError(key + ' must be finite except explicitly missing evidence (-inf)')
    return arrays


def decode(prob, evidence, mode='bilateral', *, eta, tau, sigma, cap=CAP):
    """Decode all 57 log probabilities, returning predictions/changed/score_for_quota.

    Also returns JSON-safe diagnostics and timings. EPSILON is fixed to 1e-8.
    For the three evidence modes delta=min(cap,eta*max(0,score)/sigma).
    source_only uses delta=min(cap,eta), with no numerical support scores; its
    candidates and two-room eligibility are still shared, so it is NOT a
    support-free baseline. For every mode only delta > log((p[a]+eps)/(p[b]+eps))
    + tau permits adding delta to candidate b. Ties use the lower class ID.
    Quota score is the selected candidate's delta-margin-tau; for source_only
    it is -margin (equivalent ordering with a fixed boost). Unchanged scores
    are zero and must never be ranked as changes. Sigma is required even for
    source_only for a uniform, explicitly frozen runner interface.
    """
    started = time.perf_counter()
    if mode not in MODES:
        raise ValueError('unknown decode mode: ' + str(mode))
    eta, tau = _scalar(eta, 'eta'), _scalar(tau, 'tau')
    sigma, cap = _scalar(sigma, 'sigma', positive=True), _scalar(cap, 'cap')
    if cap > CAP:
        raise ValueError('cap must not exceed the frozen log(3) limit')
    _probability(prob)
    arrays = _evidence_arrays(evidence, prob)
    baseline, candidates = arrays['baseline'], arrays['candidate_classes']
    n = len(prob)
    pred = baseline.copy()
    quota_score = np.zeros(n, dtype=np.float64)
    accepted_count = 0
    prepare_s = time.perf_counter() - started
    for start in range(0, n, 2048):
        end = min(n, start + 2048)
        p0 = np.asarray(prob[start:end], dtype=np.float64)
        cs, source = candidates[start:end], baseline[start:end]
        rows = np.arange(end - start)
        all_margins = np.log((p0[rows, source, None] + EPSILON) / (p0 + EPSILON))
        margin = all_margins[rows[:, None], cs]
        if mode == 'source_only':
            delta = np.full(cs.shape, min(cap, eta), dtype=np.float64)
        else:
            values = np.asarray(arrays[mode][start:end], dtype=np.float64)
            with np.errstate(over='ignore'):
                delta = np.minimum(cap, (eta * np.maximum(0.0, values)) / sigma)
        accepted = (arrays['available'][start:end] & (cs != source[:, None])
                    & (delta > margin + tau))
        accepted_count += int(accepted.sum())
        # Subtract the source log score from ALL 57 columns. This is the same
        # argmax but preserves a strictly positive delta-margin at an ULP-scale
        # gate boundary instead of rounding log(p[b])+delta back to log(p[a]).
        # Noncandidates/rejections keep their unchanged relative log scores.
        logits = -all_margins
        rr, kk = np.nonzero(accepted)
        logits[rr, cs[rr, kk]] += delta[rr, kk]
        winner = logits.argmax(axis=1)
        winner[~accepted.any(axis=1)] = source[~accepted.any(axis=1)]
        pred[start:end] = winner
        chosen = accepted & (cs == winner[:, None]) & (winner != source)[:, None]
        rr, kk = np.nonzero(chosen)
        ranking = -margin if mode == 'source_only' else delta - margin - tau
        quota_score[start + rr] = ranking[rr, kk]
    changed = pred != baseline
    diagnostics = {
        'mode': mode, 'num_points': int(n), 'num_classes': NUM_CLASSES,
        'retained_logprob_columns': NUM_CLASSES, 'eta': eta, 'tau': tau,
        'sigma': sigma, 'sigma_origin': 'externally_frozen_not_fitted_here',
        'cap': cap, 'epsilon': EPSILON, 'accepted_candidate_count': accepted_count,
        'changed_count': int(changed.sum()),
        'changed_fraction': float(changed.mean()) if n else 0.0,
        'source_only_is_support_free_baseline': False,
        'score_for_quota': 'negative_source_log_margin' if mode == 'source_only'
                           else 'selected_delta_minus_source_log_margin_minus_tau',
        'tie_rule': 'lower_class_id',
        'timing_scope': 'complete_decode_including_validation_allocations_and_57_class_argmax',
        'resource_measurement': 'runner',
    }
    timings = {'prepare_s': prepare_s}
    result = {'predictions': pred, 'changed': changed, 'score_for_quota': quota_score,
              'diagnostics': diagnostics, 'timings': timings}
    timings['total_s'] = time.perf_counter() - started
    return result


def apply_change_quota(pred, baseline, score, quota, *, point_id=None):
    """Keep at most floor(N*quota) already changed ORIGINAL points, without GT.

    quota is a fraction in [0,1]; N counts every input row, not a label mask.
    Sort descending score, then ascending unique original point_id. With no IDs,
    rows MUST be in original point order: row index is the ID. For concatenated
    scans, the runner must supply unique global IDs. Unreachable quotas return
    status='unreachable' and all existing changes, never forced new changes.
    """
    started = time.perf_counter()
    quota = _scalar(quota, 'quota')
    if quota > 1:
        raise ValueError('quota is a fraction in [0,1]')
    for name, value in (('pred', pred), ('baseline', baseline)):
        if (not isinstance(value, np.ndarray) or value.ndim != 1
                or value.dtype.kind not in 'iu' or np.any(value < 0)
                or np.any(value >= NUM_CLASSES)):
            raise ValueError(name + ' must be a vector of class IDs in [0,56]')
    if pred.shape != baseline.shape:
        raise ValueError('prediction/baseline shape mismatch')
    n = len(pred)
    if (not isinstance(score, np.ndarray) or score.shape != (n,) or score.dtype.kind not in 'fiu'):
        raise ValueError('score must be a real vector of shape [N]')
    ids = np.arange(n, dtype=np.int64) if point_id is None else point_id
    if (not isinstance(ids, np.ndarray) or ids.shape != (n,) or ids.dtype.kind not in 'iu'
            or np.any(ids < 0) or len(np.unique(ids)) != n):
        raise ValueError('point_id must contain N unique nonnegative original point IDs')
    changed_rows = np.flatnonzero(pred != baseline)
    if not np.isfinite(score[changed_rows]).all():
        raise ValueError('actual changes require finite quota scores')
    target = int(Decimal(str(quota)) * n)
    ordered = changed_rows[np.lexsort((ids[changed_rows], -score[changed_rows].astype(np.float64)))]
    keep = ordered[:target]
    output = baseline.copy()
    output[keep] = pred[keep]
    changed = output != baseline
    retained_score = np.zeros(n, dtype=np.float64)
    retained_score[keep] = score[keep]
    diagnostics = {
        'status': 'ok' if len(changed_rows) >= target else 'unreachable',
        'reachable': bool(len(changed_rows) >= target),
        'denominator_points': int(n), 'quota': quota, 'target_changes': int(target),
        'available_changes': int(len(changed_rows)), 'retained_changes': int(len(keep)),
        'actual_fraction': float(len(keep) / n) if n else 0.0,
        'rounding': 'floor(N*quota)', 'tie_rule': 'ascending_point_id',
        'point_id_source': 'original_row_index' if point_id is None else 'explicit',
        'forced_changes': 0,
    }
    timings = {}
    result = {'predictions': output, 'changed': changed, 'score_for_quota': retained_score,
              'diagnostics': diagnostics, 'timings': timings}
    timings['total_s'] = time.perf_counter() - started
    return result
