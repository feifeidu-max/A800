#!/usr/bin/env python3
"""N9 fixed local correspondence test; not FPFH, not an object matcher.

The caller supplies each class-independent radius-0.3m FPS patch: row zero is
its center and at most 32 subsequent rows are context tokens.  Extraction,
source center features, candidate selection and semantic labels are external.
Only five context pairs are selected: three fit one support->query rigid
transform, two plus the center pair verify it.  Verification geometry also
participates in descriptors/eligibility; it is not independent held-out data.
"""
import numpy as np


RADIUS = 0.3
MAX_CONTEXT = 32
MIN_CONTEXT = 5
BINS = 8
MIN_TRIANGLE_AREA = 1e-4
MIN_OFF_PLANE = 0.04
MAX_VERIFY_RESIDUAL = 0.04


def _array(value, name):
    data = np.asarray(value)
    if data.ndim != 2 or data.shape[1] != 3 or data.dtype.kind not in "fiu":
        raise ValueError(name + " must be a real [P,3] array")
    result = np.array(data, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError(name + " must be finite")
    return result


def describe_patch(coord, normal):
    """Return float64[P,16]: eight distance bins and eight |normal dot| bins.

    Each point is compared with all OTHER patch points.  Both histograms have
    separate L1 normalization; distance bins span [0,0.6] meters, dot bins
    [0,1].  Normal signs/magnitudes do not encode orientation or confidence.
    Radius and FPS selection are the caller's contract, not reselected here.
    """
    xyz = _array(coord, "coord")
    normals = _array(normal, "normal")
    if normals.shape != xyz.shape or not 2 <= len(xyz) <= MAX_CONTEXT + 1:
        raise ValueError("descriptor requires matching arrays and 2..33 points")
    scale = np.max(np.abs(normals), axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("normal must be nonzero")
    unit = normals / scale
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    descriptor = np.empty((len(xyz), 2 * BINS), dtype=np.float64)
    for point in range(len(xyz)):
        others = np.arange(len(xyz)) != point
        distances = np.linalg.norm(xyz[others] - xyz[point], axis=1)
        if not np.all(np.isfinite(distances)):
            raise ValueError("nonfinite descriptor distance")
        dots = np.clip(np.abs(unit[others] @ unit[point]), 0.0, 1.0)
        first = np.histogram(distances, bins=BINS, range=(0.0, 2 * RADIUS))[0]
        second = np.histogram(dots, bins=BINS, range=(0.0, 1.0))[0]
        if first.sum() != len(xyz) - 1 or second.sum() != len(xyz) - 1:
            raise ValueError("patch distances exceed descriptor range [0,0.6]")
        descriptor[point, :BINS] = first / first.sum()
        descriptor[point, BINS:] = second / second.sum()
    return descriptor


def _reuse_descriptor(value, coord, normal):
    normals = _array(normal, "normal")
    if normals.shape != coord.shape or np.any(np.max(np.abs(normals), axis=1) == 0):
        raise ValueError("cached descriptor requires matching nonzero normals")
    descriptor = np.asarray(value)
    if descriptor.shape != (len(coord), 2 * BINS) or descriptor.dtype.kind not in "fiu":
        raise ValueError("cached descriptor must be a real [P,16] array")
    descriptor = np.asarray(descriptor, dtype=np.float64)
    if not np.all(np.isfinite(descriptor)):
        raise ValueError("cached descriptor must be finite")
    return descriptor


def _match(query, support):
    """Deterministic one-to-one greedy; sort by (cost, query row, support row)."""
    costs = np.sum((query[1:, None, :] - support[None, 1:, :]) ** 2, axis=-1)
    qi, si = np.indices(costs.shape)
    qi, si, values = qi.ravel() + 1, si.ravel() + 1, costs.ravel()
    order = np.lexsort((si, qi, values))
    used_query, used_support = set(), set()
    selected, selected_costs = [], []
    for at in order:
        q, s = int(qi[at]), int(si[at])
        if q in used_query or s in used_support:
            continue
        selected.append([q, s])
        selected_costs.append(float(values[at]))
        used_query.add(q)
        used_support.add(s)
        if len(selected) == MIN_CONTEXT:
            break
    if len(selected) != MIN_CONTEXT:
        raise ValueError("insufficient unique context matches")
    return np.asarray(selected, dtype=np.int64), selected_costs


def _plane(points):
    cross = np.cross(points[1] - points[0], points[2] - points[0])
    twice_area = float(np.linalg.norm(cross))
    return 0.5 * twice_area, cross / twice_area if twice_area > 0 else None


def validate_pair(querycoords, qnorm, scoords, snorm, *, qdescriptor=None, sdescriptor=None):
    """Return a JSON-compatible fixed qualification/main/control result.

    Pair rows are [query_patch_index, support_patch_index].  R and t use column
    vectors: query = R @ support + t (row arrays: support @ R.T + t).
    eligible/control_pass share only descriptor/triangle/off-plane qualification.
    main_pass additionally requires ALL three verification residuals <=0.04m.
    A failed verification leaves eligible/control_pass true.  No fit is retried.
    descriptor_match_score = 1 / (1 + mean(selected squared-L2 costs)); this
    diagnostic uses only the five context descriptor pairs, never center cosine.
    Optional descriptors reuse describe_patch outputs exactly.  The caller must
    bind cached values to complete coord/normal identity; shape/finite checks
    cannot establish that identity.  Geometry/normal validation remains active.
    """
    result = dict(
        schema_version=1, eligible=False, main_pass=False, control_pass=False,
        reason="unvalidated", fitpairs=[], validpairs=[], contextpairs=[],
        descriptor_costs=[], descriptor_cost_mean=None, descriptor_match_score=None,
        residuals=[], R=None, t=None, detR=None, scale=1.0,
        query_triangle_area=None, support_triangle_area=None,
        query_verify_plane_distances=[], support_verify_plane_distances=[],
        center_index=0, verify_geometry_independent=False,
    )
    try:
        query = _array(querycoords, "querycoords")
        support = _array(scoords, "scoords")
        if min(len(query), len(support)) < MIN_CONTEXT + 1:
            result["reason"] = "insufficient_context"
            return result
        if max(len(query), len(support)) > MAX_CONTEXT + 1:
            result["reason"] = "too_many_context_points"
            return result
        qdescriptor = (describe_patch(query, qnorm) if qdescriptor is None else
                       _reuse_descriptor(qdescriptor, query, qnorm))
        sdescriptor = (describe_patch(support, snorm) if sdescriptor is None else
                       _reuse_descriptor(sdescriptor, support, snorm))
        pairs, costs = _match(qdescriptor, sdescriptor)
    except (ValueError, TypeError, OverflowError) as error:
        result["reason"] = "invalid_patch: " + str(error)
        return result
    fitpairs = pairs[:3]
    validpairs = np.concatenate((pairs[3:], np.array([[0, 0]], dtype=np.int64)))
    mean_cost = float(np.mean(costs))
    result.update(
        contextpairs=pairs.tolist(), fitpairs=fitpairs.tolist(),
        validpairs=validpairs.tolist(), descriptor_costs=costs,
        descriptor_cost_mean=mean_cost, descriptor_match_score=1.0 / (1.0 + mean_cost),
    )
    qfit, sfit = query[fitpairs[:, 0]], support[fitpairs[:, 1]]
    qarea, qplane = _plane(qfit)
    sarea, splane = _plane(sfit)
    result.update(query_triangle_area=qarea, support_triangle_area=sarea)
    if qarea <= MIN_TRIANGLE_AREA or sarea <= MIN_TRIANGLE_AREA:
        result["reason"] = "degenerate_fit_triangle"
        return result
    qverify, sverify = query[validpairs[:, 0]], support[validpairs[:, 1]]
    qheights = np.abs((qverify - qfit[0]) @ qplane)
    sheights = np.abs((sverify - sfit[0]) @ splane)
    result.update(query_verify_plane_distances=qheights.tolist(),
                  support_verify_plane_distances=sheights.tolist())
    if np.max(qheights) <= MIN_OFF_PLANE or np.max(sheights) <= MIN_OFF_PLANE:
        result["reason"] = "insufficient_nonplanar_verification"
        return result
    try:
        smean, qmean = sfit.mean(axis=0), qfit.mean(axis=0)
        u, _, vt = np.linalg.svd((sfit - smean).T @ (qfit - qmean))
        proper = np.eye(3, dtype=np.float64)
        proper[2, 2] = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0
        rotation = vt.T @ proper @ u.T
        translation = qmean - rotation @ smean
        residuals = np.linalg.norm(sverify @ rotation.T + translation - qverify, axis=1)
    except np.linalg.LinAlgError as error:
        result["reason"] = "rigid_svd_failed: " + str(error)
        return result
    if not (np.all(np.isfinite(rotation)) and np.all(np.isfinite(translation))
            and np.all(np.isfinite(residuals))):
        result["reason"] = "nonfinite_rigid_result"
        return result
    passed = bool(np.all(residuals <= MAX_VERIFY_RESIDUAL))
    result.update(
        eligible=True, control_pass=True, main_pass=passed,
        reason="passed" if passed else "heldout_residual_exceeds_0.04m",
        residuals=residuals.tolist(), R=rotation.tolist(), t=translation.tolist(),
        detR=float(np.linalg.det(rotation)),
    )
    return result
