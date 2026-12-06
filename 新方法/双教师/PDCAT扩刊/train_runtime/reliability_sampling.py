"""Training-only reliability and exposure sampling mathematics.

Callers are responsible for the provenance of authorization, correctness,
post-gate validity and stable original scene/patch identifiers. No labels,
features, patches, trainer state or remote resources are read by this module.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


KAPPA = 4.0
NUM_BINS = 8


class _FrozenSlots:
    """Preserve frozen slotted records and pickle support on Python 3.8."""

    __slots__ = ()

    def __reduce__(self):
        return (type(self), tuple(getattr(self, name) for name in self.__slots__))


def _integers(values, name, maximum=None):
    values = np.asarray(values)
    if values.size and values.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integers")
    if values.size and (np.any(values < 0) or np.any(values > np.iinfo(np.int64).max)):
        raise ValueError(f"{name} contains an out-of-range integer")
    values = values.astype(np.int64, copy=False)
    if maximum is not None and np.any(values > maximum):
        raise ValueError(f"{name} must be at most {maximum}")
    return values


def _numbers(values, name):
    try:
        values = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite nonnegative numbers") from exc
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f"{name} must contain finite nonnegative numbers")
    return values


def _booleans(values, name):
    values = np.asarray(values)
    if values.size and values.dtype.kind != "b":
        raise ValueError(f"{name} must contain booleans")
    return values.astype(bool, copy=False)


def _vector(values, name):
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return values


def _same_length(**arrays):
    if len({len(value) for value in arrays.values()}) > 1:
        raise ValueError("input vectors must have the same length")


def _source_ids(values, name):
    values = _vector(np.asarray(values, dtype=object), name)
    kind = None
    for value in values:
        if isinstance(value, str):
            this_kind = "string"
            if not value.strip():
                raise ValueError(f"{name} contains an empty ID")
        elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            this_kind = "integer"
            if value < 0 or value > np.iinfo(np.int64).max:
                raise ValueError(f"{name} contains an out-of-range ID")
        else:
            raise ValueError(f"{name} must contain known string or integer IDs")
        if kind is not None and kind != this_kind:
            raise ValueError(f"{name} must not mix string and integer IDs")
        kind = this_kind
    return values


def _codes(values):
    if not len(values):
        return np.empty(0, dtype=np.int64)
    return np.unique(values, return_inverse=True)[1]


def _scalar_or_array(values):
    return values.item() if values.ndim == 0 else values


def evidence_bins(agreement, semantic_high, instance_high):
    """Encode three known boolean evidence features in [0, 7]."""
    agreement, semantic_high, instance_high = np.broadcast_arrays(
        _booleans(agreement, "agreement"),
        _booleans(semantic_high, "semantic_high"),
        _booleans(instance_high, "instance_high"),
    )
    bins = 4 * agreement.astype(np.int64) + 2 * semantic_high.astype(np.int64)
    return _scalar_or_array(bins + instance_high.astype(np.int64))


@dataclass(frozen=True)
class CorrectnessEvidence(_FrozenSlots):
    """Parallel vectors of candidates with caller-verified authorization.

    ``correct`` is 0/1 or None. None and unauthorized records are skipped,
    never converted to negative labels. NaN and invalid numbers are errors.
    The caller must use only the permitted training/fold evidence.
    """

    __slots__ = ("scene_ids", "class_ids", "bin_ids", "correct", "authorized")

    scene_ids: object
    class_ids: object
    bin_ids: object
    correct: object
    authorized: object


def _correctness_groups(evidence):
    if not isinstance(evidence, CorrectnessEvidence):
        raise ValueError("expected CorrectnessEvidence")
    scenes = _source_ids(evidence.scene_ids, "scene_ids")
    classes = _vector(_integers(evidence.class_ids, "class_ids"), "class_ids")
    bins = _vector(_integers(evidence.bin_ids, "bin_ids", NUM_BINS - 1), "bin_ids")
    correct = _vector(np.asarray(evidence.correct, dtype=object), "correct")
    authorized = _vector(_booleans(evidence.authorized, "authorized"), "authorized")
    _same_length(scenes=scenes, classes=classes, bins=bins, correct=correct, authorized=authorized)

    known = np.fromiter((value is not None for value in correct), dtype=bool, count=len(correct))
    numeric_types = (bool, int, float, np.bool_, np.integer, np.floating)
    if any(not isinstance(value, numeric_types) for value in correct[known]):
        raise ValueError("correct must contain only 0, 1 or None")
    try:
        known_values = np.asarray(correct[known], dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("correct must contain only 0, 1 or None") from exc
    if not np.all(np.isfinite(known_values)) or np.any((known_values != 0) & (known_values != 1)):
        raise ValueError("correct must contain only 0, 1 or None")
    values = np.zeros(len(correct), dtype=np.float64)
    values[known] = known_values
    keep = known & authorized
    if not np.any(keep):
        return np.empty((0, 3), dtype=np.int64), np.empty(0), 0

    keys = np.column_stack((_codes(scenes[keep]), classes[keep], bins[keep]))
    groups, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    means = np.bincount(inverse, weights=values[keep]) / counts
    return groups, means, int(np.count_nonzero(keep))


def _shared_prior(groups, means, feature, size, global_prior):
    if not len(groups):
        return np.full(size, global_prior), np.zeros(size, dtype=np.int64)
    scene_feature = np.column_stack((groups[:, 0], feature))
    keys, inverse, counts = np.unique(scene_feature, axis=0, return_inverse=True, return_counts=True)
    scene_means = np.bincount(inverse, weights=means) / counts
    sums = np.bincount(keys[:, 1], weights=scene_means, minlength=size)
    scene_counts = np.bincount(keys[:, 1], minlength=size)
    return (sums + KAPPA * global_prior) / (scene_counts + KAPPA), scene_counts


@dataclass(frozen=True)
class ReliabilityModel(_FrozenSlots):
    """Frozen fitted table; an unknown class falls back to the shared bin."""

    __slots__ = (
        "global_prior", "global_is_fallback", "bin_prior", "semantic_prior",
        "class_ids", "class_bin_scores", "bin_scene_counts", "prior_records_used",
        "class_records_used",
    )

    global_prior: float
    global_is_fallback: bool
    bin_prior: tuple
    semantic_prior: tuple
    class_ids: tuple
    class_bin_scores: tuple
    bin_scene_counts: tuple
    prior_records_used: int
    class_records_used: int

    def score(self, class_ids, bin_ids):
        classes, bins = np.broadcast_arrays(
            _integers(class_ids, "class_ids"),
            _integers(bin_ids, "bin_ids", NUM_BINS - 1),
        )
        flat_classes, flat_bins = classes.ravel(), bins.ravel()
        scores = np.asarray(self.bin_prior)[flat_bins].copy()
        if self.class_ids:
            known = np.asarray(self.class_ids, dtype=np.int64)
            positions = np.searchsorted(known, flat_classes)
            matches = positions < len(known)
            matches[matches] &= known[positions[matches]] == flat_classes[matches]
            table = np.asarray(self.class_bin_scores)
            scores[matches] = table[positions[matches], flat_bins[matches]]
        return _scalar_or_array(scores.reshape(classes.shape))

    def score_semantic_only(self, semantic_bins):
        """Use only the shared prior when the instance feature is unavailable.

        semantic_bins is 2 * agreement + semantic_high, with both features
        known. It is not a class-specific estimate or a fabricated instance bit.
        """
        bins = _integers(semantic_bins, "semantic_bins", 3)
        return _scalar_or_array(np.asarray(self.semantic_prior)[bins])


def fit_reliability(prior_evidence, class_evidence, *, fallback_prior=None):
    """Fit scene-equal global, shared-bin and class/bin reliability tables.

    The first input contains permitted simulated-base evidence; the second
    contains permitted fold-specific evidence. Each (scene, class, bin) first
    casts one mean correctness vote. Shared tables collapse votes to one per
    scene before fitting, and both shrinkage steps use KAPPA=4. Unless a
    class/bin contains a known incorrect prediction, use the shared prior instead of
    fitting from positive-only evidence. When there is no usable simulated-base
    evidence, an explicit fallback_prior in [0, 1] is required; it is marked
    as a fallback, not an estimate.
    """
    if fallback_prior is not None:
        fallback = _numbers(fallback_prior, "fallback_prior")
        if fallback.ndim != 0 or fallback > 1:
            raise ValueError("fallback_prior must be a scalar in [0, 1]")
        fallback_prior = float(fallback)
    prior_groups, prior_means, prior_used = _correctness_groups(prior_evidence)
    class_groups, class_means, class_used = _correctness_groups(class_evidence)
    is_fallback = not len(prior_groups)
    if is_fallback:
        if fallback_prior is None:
            raise ValueError("no authorized known prior evidence; supply fallback_prior explicitly")
        global_prior = fallback_prior
    else:
        sums = np.bincount(prior_groups[:, 0], weights=prior_means)
        counts = np.bincount(prior_groups[:, 0])
        global_prior = float(np.mean(sums / counts))

    bin_prior, bin_counts = _shared_prior(
        prior_groups, prior_means, prior_groups[:, 2], NUM_BINS, global_prior
    )
    semantic_prior, _ = _shared_prior(
        prior_groups, prior_means, prior_groups[:, 2] // 2, 4, global_prior
    )
    class_ids, inverse = np.unique(class_groups[:, 1], return_inverse=True)
    sums = np.zeros((len(class_ids), NUM_BINS))
    counts = np.zeros((len(class_ids), NUM_BINS), dtype=np.int64)
    negative_scenes = np.zeros((len(class_ids), NUM_BINS), dtype=np.int64)
    np.add.at(sums, (inverse, class_groups[:, 2]), class_means)
    np.add.at(counts, (inverse, class_groups[:, 2]), 1)
    np.add.at(negative_scenes, (inverse, class_groups[:, 2]), class_means < 1)
    estimates = (sums + KAPPA * bin_prior) / (counts + KAPPA)
    scores = np.where(negative_scenes > 0, estimates, bin_prior)
    return ReliabilityModel(
        global_prior=global_prior,
        global_is_fallback=is_fallback,
        bin_prior=tuple(map(float, bin_prior)),
        semantic_prior=tuple(map(float, semantic_prior)),
        class_ids=tuple(map(int, class_ids)),
        class_bin_scores=tuple(tuple(map(float, row)) for row in scores),
        bin_scene_counts=tuple(map(int, bin_counts)),
        prior_records_used=prior_used,
        class_records_used=class_used,
    )


def raw_pseudo_weight(reliability, class_weight=None):
    """Replace the old pseudo-label weight with w_class * (0.25 + 0.75*r)."""
    reliability = _numbers(reliability, "reliability")
    if np.any(reliability > 1):
        raise ValueError("reliability must be in [0, 1]")
    weight = 1.0 if class_weight is None else _numbers(class_weight, "class_weight")
    result = weight * (0.25 + 0.75 * reliability)
    if not np.all(np.isfinite(result)):
        raise ValueError("pseudo-label weight overflow")
    return _scalar_or_array(np.asarray(result))


def _classes(values):
    values = _vector(_integers(values, "classes"), "classes")
    if not len(values) or len(np.unique(values)) != len(values):
        raise ValueError("classes must be nonempty and unique")
    return values


@dataclass(frozen=True)
class ExposureSummary(_FrozenSlots):
    __slots__ = ("class_ids", "support", "anchor", "total")

    class_ids: tuple
    support: tuple
    anchor: tuple
    total: tuple


def aggregate_exposure(classes, source_ids, class_ids, weights, valid, trusted, kind, *, cap=1.0):
    """Aggregate post-gate support and trusted-anchor exposure per source/class.

    kind is 'support', 'anchor' or 'pseudo'; ordinary pseudo-labels never
    contribute. The cap applies to support + anchor jointly, with proportional
    attribution for the two reported subtotals. Use original source IDs, and
    gather records across workers *before* capping: summing independently
    capped worker summaries would overcount a shared source.
    """
    classes = _classes(classes)
    sources = _source_ids(source_ids, "source_ids")
    labels = _vector(_integers(class_ids, "class_ids"), "class_ids")
    weights = _vector(_numbers(weights, "weights"), "weights")
    valid = _vector(_booleans(valid, "valid"), "valid")
    trusted = _vector(_booleans(trusted, "trusted"), "trusted")
    kind = _vector(np.asarray(kind, dtype=str), "kind")
    _same_length(sources=sources, labels=labels, weights=weights, valid=valid, trusted=trusted, kind=kind)
    if not np.all(np.isin(labels, classes)):
        raise ValueError("class_ids must belong to classes")
    if not np.all(np.isin(kind, ["support", "anchor", "pseudo"])):
        raise ValueError("kind must be support, anchor or pseudo")
    cap = _numbers(cap, "cap")
    if cap.ndim != 0 or cap <= 0:
        raise ValueError("cap must be a positive scalar")
    cap = float(cap)

    support = np.zeros(len(classes))
    anchor = np.zeros(len(classes))
    keep = valid & trusted & (kind != "pseudo")
    if np.any(keep):
        keys = np.column_stack((_codes(sources[keep]), labels[keep]))
        groups, inverse = np.unique(keys, axis=0, return_inverse=True)
        kept_weights = weights[keep]
        kept_kind = kind[keep]
        support_sums = np.bincount(inverse, weights=kept_weights * (kept_kind == "support"))
        anchor_sums = np.bincount(inverse, weights=kept_weights * (kept_kind == "anchor"))
        group_totals = support_sums + anchor_sums
        if not np.all(np.isfinite(group_totals)):
            raise ValueError("exposure sum overflow")
        scale = np.ones_like(group_totals)
        np.divide(np.minimum(group_totals, cap), group_totals, out=scale, where=group_totals > 0)
        order = np.argsort(classes)
        indices = order[np.searchsorted(classes[order], groups[:, 1])]
        np.add.at(support, indices, support_sums * scale)
        np.add.at(anchor, indices, anchor_sums * scale)
    total = support + anchor
    if not np.all(np.isfinite(total)):
        raise ValueError("exposure sum overflow")
    return ExposureSummary(
        tuple(map(int, classes)), tuple(map(float, support)),
        tuple(map(float, anchor)), tuple(map(float, total)),
    )


@dataclass(frozen=True)
class EpochSamplingState(_FrozenSlots):
    """Immutable, JSON-serializable sampling snapshot for worker publication."""

    __slots__ = ("class_ids", "base_probabilities", "probabilities", "multipliers", "exposure")

    class_ids: tuple
    base_probabilities: tuple
    probabilities: tuple
    multipliers: tuple
    exposure: Optional[tuple]

    def __post_init__(self):
        classes = _classes(self.class_ids)
        object.__setattr__(self, "class_ids", tuple(map(int, classes)))
        for name in ("base_probabilities", "probabilities", "multipliers", "exposure"):
            values = getattr(self, name)
            if name == "exposure" and values is None:
                continue
            values = _vector(_numbers(values, name), name)
            if len(values) != len(classes):
                raise ValueError(f"{name} must match classes")
            if name in ("base_probabilities", "probabilities") and not np.isclose(
                np.sum(values), 1.0, rtol=1e-12, atol=1e-12
            ):
                raise ValueError(f"{name} must sum to 1")
            if name == "multipliers" and np.any((values < 0.5) | (values > 2.0)):
                raise ValueError("multipliers must be in [0.5, 2]")
            object.__setattr__(self, name, tuple(map(float, values)))

    def to_payload(self):
        return {
            "class_ids": list(self.class_ids),
            "base_probabilities": list(self.base_probabilities),
            "probabilities": list(self.probabilities),
            "multipliers": list(self.multipliers),
            "exposure": None if self.exposure is None else list(self.exposure),
        }

    @classmethod
    def from_payload(cls, payload):
        return cls(**payload)


def epoch_sampling_state(classes, base_distribution, previous_exposure=None):
    """Build the next epoch snapshot from the previous epoch, or cold-start."""
    classes = _classes(classes)
    base = _vector(_numbers(base_distribution, "base_distribution"), "base_distribution")
    if len(base) != len(classes) or not np.any(base > 0):
        raise ValueError("base_distribution must match classes and have positive mass")
    positive_base = base > 0
    base = base / np.max(base)
    base = base / np.sum(base)
    if np.any(positive_base & (base == 0)):
        raise ValueError("base_distribution has an unrepresentable probability range")
    exposure = None
    multipliers = np.ones(len(classes))
    if previous_exposure is not None:
        if not isinstance(previous_exposure, ExposureSummary):
            raise ValueError("previous_exposure must be an ExposureSummary")
        if tuple(map(int, classes)) != previous_exposure.class_ids:
            raise ValueError("previous exposure classes/order must match")
        exposure = _vector(_numbers(previous_exposure.total, "previous exposure"), "previous exposure")
        if len(exposure) != len(classes):
            raise ValueError("previous exposure must match classes")
        priority = 1.0 / np.sqrt(exposure + 1.0)
        multipliers = np.clip(priority / np.mean(priority), 0.5, 2.0)
    probabilities = base * multipliers
    probabilities /= np.sum(probabilities)
    if np.any(positive_base & (probabilities == 0)):
        raise ValueError("sampling probability underflowed to zero")
    return EpochSamplingState(
        tuple(map(int, classes)), tuple(map(float, base)),
        tuple(map(float, probabilities)), tuple(map(float, multipliers)),
        None if exposure is None else tuple(map(float, exposure)),
    )


def sample_classes(state, nslots, *, seed=None):
    """Draw exactly nslots distinct classes; no global patch quota is managed."""
    if not isinstance(state, EpochSamplingState):
        raise ValueError("state must be an EpochSamplingState")
    if isinstance(nslots, (bool, np.bool_)) or not isinstance(nslots, (int, np.integer)) or nslots < 0:
        raise ValueError("nslots must be a nonnegative integer")
    probabilities = np.asarray(state.probabilities)
    if nslots > np.count_nonzero(probabilities):
        raise ValueError("not enough classes with positive probability for sampling without replacement")
    rng = np.random.default_rng(seed)
    return rng.choice(np.asarray(state.class_ids), size=int(nslots), replace=False, p=probabilities)
