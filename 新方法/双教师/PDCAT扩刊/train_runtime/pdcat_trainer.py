"""Training-only PDCAT extension. No inference code is changed.

Configuration keys: pdcat_enable_a, pdcat_enable_b, pdcat_reliability_json,
pilot_optimizer_steps, deadline_utc8, pdcat_max_group_seconds and optional
pdcat_resume_path. The deadline may alternatively be supplied as the
PDCAT_GPU_DEADLINE_UTC8 environment variable. Reliability JSON uses schema pdcat_reliability_v1, a
training-only provenance object, the fitted ReliabilityModel fields under
``model``, and quantiles ``semantic_margin`` and ``instance_conf``. Semantic
margin is the difference of the largest two softmax probabilities. Agreement
means VLM argmax equals the valid instance-teacher label.

This module can be imported without Pointcept for CPU tests. Registration and
training require the archived hop3d_extensions module and the original stack.
"""

import copy
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from . import reliability_sampling as rs
except ImportError:
    import reliability_sampling as rs


SCHEMA = "pdcat_reliability_v1"
PLAN_SCHEMA = "pdcat_support_plan_v1"
SOURCE_NAMES = ("unknown", "base", "support", "anchor", "pseudo")
EXPOSURE_UNITS = ("point_mass_v1", "median_source_mass_v2")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize_source_exposure(classes, exposure, unit="point_mass_v1"):
    _require(unit in EXPOSURE_UNITS, "unknown exposure unit")
    sources, labels, weights, kinds, totals = [], [], [], [], []
    for (source, cls), pair in sorted(exposure.items()):
        values = np.asarray(pair, dtype=np.float64)
        _require(values.shape == (2,) and np.isfinite(values).all() and (values >= 0).all(),
                 "invalid support/anchor source mass")
        total = float(values.sum())
        _require(math.isfinite(total), "source exposure overflow")
        if total > 0:
            totals.append(total)
        for index, kind in enumerate(("support", "anchor")):
            if values[index] > 0:
                sources.append(source)
                labels.append(cls)
                weights.append(float(values[index]))
                kinds.append(kind)
    scale = float(np.median(totals)) if unit == "median_source_mass_v2" and totals else 1.0
    _require(math.isfinite(scale) and scale > 0, "invalid source exposure scale")
    summary = rs.aggregate_exposure(classes, sources, labels, np.asarray(weights) / scale,
                                    [True] * len(sources), [True] * len(sources), kinds, cap=1.0)
    diagnostics = {"unit": unit, "source_mass_scale": scale, "positive_source_classes": len(totals),
                   "sources_below_cap": sum(total < scale for total in totals)}
    return summary, diagnostics


def _int_vector(values, name, minimum, maximum):
    value = np.asarray(values)
    _require(value.ndim == 1 and (not value.size or value.dtype.kind in "iu"),
             name + " must be a one-dimensional integer vector")
    if value.size:
        _require(np.all((value >= minimum) & (value <= maximum)), name + " out of range")
    return value.astype(np.int64, copy=False)


def _bool_vector(values, name):
    value = np.asarray(values)
    _require(value.ndim == 1 and (not value.size or value.dtype.kind == "b"),
             name + " must be a one-dimensional boolean vector")
    return value.astype(bool, copy=False)


def _float_vector(values, name, minimum=0.0, maximum=1.0):
    value = np.asarray(values, dtype=np.float64)
    _require(value.ndim == 1 and np.isfinite(value).all() and
             np.all((value >= minimum) & (value <= maximum)), name + " out of range")
    return value


def _lengths(**values):
    _require(len({len(value) for value in values.values()}) <= 1,
             "point-aligned fields must have exactly the same length")


def source_partitions(original, target, pseudo_mask, source_kind, anchor_mask,
                      num_base, num_classes):
    """Validate target calibration and return disjoint, exhaustive source masks."""
    _require(0 < num_base < num_classes, "invalid class space")
    original = _int_vector(original, "segment", -1, num_classes - 1)
    target = _int_vector(target, "target", -1, num_classes - 1)
    pseudo = _bool_vector(pseudo_mask, "pseudo_mask")
    kinds = _int_vector(source_kind, "source_kind", 0, 3)
    anchors = _bool_vector(anchor_mask, "anchor_mask")
    _lengths(original=original, target=target, pseudo=pseudo, kinds=kinds, anchors=anchors)
    _require(np.array_equal(pseudo, (original == -1) & (target >= 0)),
             "pseudo mask disagrees with target assignments")
    _require(np.all(target[original >= 0] == original[original >= 0]),
             "target calibration overwrote original supervision")
    _require(np.array_equal(kinds == 0, original == -1), "source kind and segment disagree")
    _require(np.array_equal(anchors, kinds == 3), "anchor mask and source kind disagree")
    _require(np.all(original[kinds == 1] < num_base), "base source has novel label")
    _require(np.all(original[(kinds == 2) | (kinds == 3)] >= num_base),
             "support/anchor source has base label")
    _require(np.all(target[pseudo] >= num_base), "pseudo label is not novel")
    final = kinds.copy()
    final[pseudo] = 4
    masks = tuple(final == i for i in range(5))
    _require(np.array_equal(np.sum(np.stack(masks), axis=0), np.ones(len(final), dtype=int)),
             "source partitions overlap or omit points")
    _require(np.array_equal(final == 0, target == -1), "ignored points are not source 0")
    confusion = np.zeros((5, 5), dtype=np.int64)
    np.add.at(confusion, (kinds, final), 1)
    return final, masks, confusion


def validate_point_identity(source_ids, point_ids, kinds, mask, source_table):
    source = _int_vector(source_ids, "ext_source_id", 0, np.iinfo(np.int64).max)
    point = _int_vector(point_ids, "ext_point_id", 0, np.iinfo(np.int64).max)
    kinds = _int_vector(kinds, "ext_source_kind", 0, 3)
    mask = _int_vector(mask, "mask", 0, 1)
    _lengths(source=source, point=point, kinds=kinds, mask=mask)
    for sid in np.unique(source):
        _require(int(sid) in source_table, "unknown ext_source_id")
        row = source_table[int(sid)]
        at = source == sid
        _require(np.all(point[at] < row["n_points"]), "ext_point_id outside source")
        if row["kind"] == "base":
            _require(np.all(mask[at] == 1) and np.all(kinds[at] != 2), "invalid base source")
        elif row["kind"] == "support":
            _require(np.all(mask[at] == 0) and np.all(np.isin(kinds[at], [0, 2])),
                     "invalid support source")
        else:
            raise ValueError("unknown source table kind")


def reliability_from_payload(payload, support_sha256, class_names):
    _require(isinstance(payload, dict) and payload.get("schema") == SCHEMA,
             "invalid reliability schema")
    provenance = payload.get("provenance")
    _require(isinstance(provenance, dict) and provenance.get("fit_split") == "train" and
             provenance.get("validation_gt_used") is False and
             provenance.get("test_gt_used") is False and
             provenance.get("support_sha256") == support_sha256 and
             provenance.get("class_names") == list(class_names),
             "reliability provenance or class/support identity mismatch")
    _require(provenance.get("semantic_margin") == "softmax_top2_difference" and
             provenance.get("agreement") == "vlm_argmax_equals_instance_label",
             "reliability feature definitions mismatch")
    table = payload.get("model")
    _require(isinstance(table, dict) and table.get("global_is_fallback") is False and
             isinstance(table.get("prior_records_used"), int) and
             not isinstance(table.get("prior_records_used"), bool) and
             table["prior_records_used"] > 0, "a fitted non-fallback prior is required")
    expected = set(rs.ReliabilityModel.__slots__)
    _require(set(table) == expected, "unexpected reliability model fields")
    ids = _int_vector(table["class_ids"], "reliability class_ids", 0, len(class_names) - 1)
    _require(not len(ids) or np.all(ids[1:] > ids[:-1]), "class IDs must be sorted and unique")
    for field, length in (("bin_prior", 8), ("semantic_prior", 4)):
        _require(len(_float_vector(table[field], field)) == length, "invalid " + field)
    scores = np.asarray(table["class_bin_scores"], dtype=np.float64)
    if not len(ids) and scores.size == 0:
        scores = scores.reshape((0, 8))
    _require(scores.shape == (len(ids), 8) and np.isfinite(scores).all() and
             np.all((scores >= 0) & (scores <= 1)), "invalid class/bin scores")
    _require(len(_int_vector(table["bin_scene_counts"], "bin_scene_counts", 0,
                             np.iinfo(np.int64).max)) == 8, "invalid bin scene counts")
    _require(isinstance(table["class_records_used"], int) and
             not isinstance(table["class_records_used"], bool) and table["class_records_used"] >= 0,
             "invalid class record count")
    _float_vector([table["global_prior"]], "global_prior")
    quantiles = payload.get("quantiles")
    _require(isinstance(quantiles, dict) and set(quantiles) == {"semantic_margin", "instance_conf"},
             "missing shared quantiles")
    for name in quantiles:
        _require(len(_float_vector([quantiles[name]], name)) == 1, "invalid quantile")
    return rs.ReliabilityModel(**table), dict(quantiles)


def validate_instance_evidence(labels, confidence, valid, num_classes):
    labels = _int_vector(labels, "instance labels", -1, num_classes - 1)
    confidence = _float_vector(confidence, "instance confidence")
    valid = _bool_vector(valid, "instance valid")
    _lengths(labels=labels, confidence=confidence, valid=valid)
    _require(np.all(labels[valid] >= 0), "valid instance evidence has no label")
    return labels, confidence, valid


def pseudo_reliability(model, quantiles, targets, semantic_labels, margins,
                       instance_labels, instance_conf, instance_valid, num_classes):
    """Unknown agreement falls back to the global prior, never to false."""
    targets = _int_vector(targets, "pseudo targets", 0, num_classes - 1)
    sem = _int_vector(semantic_labels, "semantic labels", 0, num_classes - 1)
    margins = _float_vector(margins, "semantic margins")
    ins = _int_vector(instance_labels, "instance labels", -1, num_classes - 1)
    conf = _float_vector(instance_conf, "instance confidence")
    valid = _bool_vector(instance_valid, "instance valid")
    _lengths(targets=targets, sem=sem, margins=margins, ins=ins, conf=conf, valid=valid)
    _require(np.all(ins[valid] >= 0), "valid instance evidence has no label")
    result = np.full(len(targets), model.global_prior, dtype=np.float64)
    if valid.any():
        bins = rs.evidence_bins(sem[valid] == ins[valid],
                                margins[valid] >= quantiles["semantic_margin"],
                                conf[valid] >= quantiles["instance_conf"])
        result[valid] = model.score(targets[valid], bins)
    return result, {"known_instance": int(valid.sum()), "global_fallback": int((~valid).sum())}


def point_weights(target, final_source, anchor_conf, class_weights, reliability=None,
                  noise_ids=(), noise_weight=0.4):
    """Return raw and supervised-mean-normalized C or A weights."""
    cw = _float_vector(class_weights, "class weights", maximum=float("inf"))
    _require(len(cw) > 0, "empty class weights")
    target = _int_vector(target, "target", -1, len(cw) - 1)
    source = _int_vector(final_source, "final source", 0, 4)
    conf = _float_vector(anchor_conf, "anchor confidence")
    _lengths(target=target, source=source, conf=conf)
    _require(np.array_equal(source == 0, target == -1), "source/target mismatch")
    noise = _int_vector(noise_ids, "noise class IDs", 0, len(cw) - 1)
    _require(np.isfinite(noise_weight) and noise_weight >= 0, "invalid noise weight")
    valid, anchor, pseudo = target >= 0, source == 3, source == 4
    raw = np.zeros(len(target), dtype=np.float64)
    raw[valid] = cw[target[valid]]
    raw[anchor] *= np.clip(1.0 + 3.0 * (conf[anchor] - 0.6), 0.3, 3.0)
    if reliability is not None:
        r = _float_vector(reliability, "reliability")
        _require(len(r) == int(pseudo.sum()), "reliability must match pseudo points")
        raw[pseudo] = rs.raw_pseudo_weight(r, cw[target[pseudo]])
    elif len(noise):
        raw[pseudo & np.isin(target, noise)] = noise_weight
    normalized = raw.copy()
    if valid.any():
        mean = raw[valid].mean()
        _require(np.isfinite(mean) and mean > 0, "supervised weights have zero mean")
        normalized[valid] /= mean
    return raw, normalized


def _plan_feasible(capacities, excluded, remaining_here, remaining_rows, slots):
    eligible = [i for i, cap in enumerate(capacities) if cap > 0 and i not in excluded]
    if len(eligible) < remaining_here:
        return False
    future_capacity = sum(min(cap, remaining_rows) for cap in capacities)
    free_for_current = sum(capacities[i] > remaining_rows for i in eligible)
    future_capacity -= max(0, remaining_here - free_for_current)
    return future_capacity >= remaining_rows * slots


def build_support_plan(records, n_samples, slots, epoch, seed, previous_exposure=None):
    """Plan all existing slots with distinct classes and hard per-record quotas."""
    _require(isinstance(n_samples, int) and not isinstance(n_samples, bool) and n_samples > 0,
             "n_samples must be positive")
    _require(isinstance(slots, int) and not isinstance(slots, bool) and slots > 0,
             "slots must be positive")
    _require(isinstance(epoch, int) and not isinstance(epoch, bool) and epoch >= 0, "invalid epoch")
    _require(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0, "invalid seed")
    by_class = {}
    for idx, record in enumerate(records):
        _require(isinstance(record, dict), "invalid support record")
        for field in ("raw_id", "basefirst_id"):
            _require(isinstance(record.get(field), int) and not isinstance(record[field], bool) and
                     record[field] >= 0, "invalid support record " + field)
        _require(isinstance(record.get("mask_path"), str) and record["mask_path"],
                 "support record missing mask path")
        by_class.setdefault(record["basefirst_id"], []).append(idx)
    classes = sorted(by_class)
    _require(len(classes) >= slots, "not enough distinct classes")
    state = rs.epoch_sampling_state(classes, [1.0] * len(classes), previous_exposure)
    quotas = [0] * len(records)
    for cls in classes:
        group = by_class[cls]
        denominator = len(classes) * len(group)
        limit = (2 * n_samples * slots + denominator - 1) // denominator
        for idx in group:
            quotas[idx] = limit
    remaining = quotas.copy()
    capacities = [sum(remaining[i] for i in by_class[cls]) for cls in classes]
    _require(_plan_feasible(capacities, set(), slots, n_samples - 1, slots),
             "support quotas cannot fill all slots")
    seed_bytes = (str(seed) + ":" + str(epoch)).encode("ascii")
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_bytes).digest()[:16], "big"))
    samples = []
    for row in range(n_samples):
        selected, indices = set(), []
        rows_left = n_samples - row - 1
        for column in range(slots):
            candidates = []
            for pos, capacity in enumerate(capacities):
                if capacity <= 0 or pos in selected:
                    continue
                capacities[pos] -= 1
                feasible = _plan_feasible(capacities, selected | {pos}, slots - column - 1,
                                          rows_left, slots)
                capacities[pos] += 1
                if feasible:
                    candidates.append(pos)
            _require(bool(candidates), "support quotas cannot fill all slots")
            p = np.asarray([state.probabilities[i] for i in candidates], dtype=np.float64)
            _require(p.sum() > 0, "no positive-probability feasible class")
            pos = candidates[int(rng.choice(len(candidates), p=p / p.sum()))]
            choices = [i for i in by_class[classes[pos]] if remaining[i] > 0]
            record_index = choices[int(rng.integers(len(choices)))]
            remaining[record_index] -= 1
            capacities[pos] -= 1
            selected.add(pos)
            indices.append(record_index)
        samples.append(indices)
    return {"schema": PLAN_SCHEMA, "epoch": epoch, "samples": samples,
            "record_quotas": quotas, "sampling_state": state.to_payload()}


def optimizer_step(optimizer, scheduler, scaler=None, project=None):
    """Return whether a real optimizer step occurred, including AMP overflow."""
    if scaler is not None:
        if project is not None:
            scaler.unscale_(optimizer)
            project()
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        stepped = scaler.get_scale() >= old_scale
    else:
        if project is not None:
            project()
        optimizer.step()
        stepped = True
    if stepped:
        scheduler.step()
    return stepped


def parse_deadline(value):
    _require(isinstance(value, str), "deadline_utc8 must be an ISO-8601 timestamp")
    result = datetime.fromisoformat(value)
    _require(result.tzinfo is not None and result.utcoffset() == timedelta(hours=8),
             "deadline_utc8 must explicitly use UTC+08:00")
    return result


def resolve_deadline(config_value=None, environ=None):
    environ = os.environ if environ is None else environ
    env_value = environ.get("PDCAT_GPU_DEADLINE_UTC8")
    _require(config_value is not None or env_value is not None,
             "deadline_utc8 or PDCAT_GPU_DEADLINE_UTC8 is required")
    configured = None if config_value is None else parse_deadline(config_value)
    external = None if env_value is None else parse_deadline(env_value)
    _require(configured is None or external is None or configured == external,
             "config and environment GPU deadlines disagree")
    return configured if configured is not None else external


def deadline_due(deadline, now, group_seconds=0):
    _require(isinstance(group_seconds, (int, float)) and not isinstance(group_seconds, bool) and
             math.isfinite(group_seconds) and group_seconds >= 0, "invalid group time budget")
    _require(now.tzinfo is not None, "now must be timezone-aware")
    return now >= deadline - timedelta(seconds=300 + group_seconds)


def group_budget_exceeded(elapsed, budget):
    _require(isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and elapsed >= 0,
             "invalid observed group time")
    _require(isinstance(budget, (int, float)) and math.isfinite(budget) and budget > 0,
             "invalid group time budget")
    return elapsed > budget


def capture_rng(include_cuda=False):
    result = {"python": random.getstate(), "numpy": np.random.get_state(),
              "torch": torch.get_rng_state()}
    if include_cuda:
        result["cuda"] = torch.cuda.get_rng_state_all()
    return result


def restore_rng(state, include_cuda=False):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if include_cuda:
        torch.cuda.set_rng_state_all(state["cuda"])


def isolate_loader_rng(loader, seed):
    _require(isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed < 2 ** 63,
             "a fixed nonnegative 63-bit seed is required")
    sampler = loader.sampler
    _require(isinstance(sampler, torch.utils.data.RandomSampler) and not sampler.replacement,
             "the original non-replacement scene sampler is required")
    if sampler.generator is None:
        sampler.generator = torch.Generator().manual_seed(seed)
    if loader.generator is None:
        loader.generator = torch.Generator().manual_seed(seed ^ 0x50444341)


class _SupportPlanReplayDataset(torch.utils.data.Dataset):
    """Keep the baseline support-selection RNG consumption when using a plan."""

    def __init__(self, dataset):
        object.__setattr__(self, "_dataset", dataset)

    def __getattr__(self, name):
        if name == "_dataset":
            raise AttributeError(name)
        return getattr(self._dataset, name)

    def __setattr__(self, name, value):
        if name == "_dataset":
            object.__setattr__(self, name, value)
        else:
            setattr(self._dataset, name, value)

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index):
        ds = self._dataset
        if ds.support_plan is not None:
            original_classes = random.sample(list(ds.class_records), ds.nb_mix_blks)
            for cls in original_classes:
                random.sample(ds.class_records[cls], 1)
        return ds[index]


def _cpu(value):
    _require(isinstance(value, torch.Tensor), "expected collated tensor")
    return value.detach().cpu().numpy()


def _atomic_json(path, payload, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if immutable and path.exists():
        _require(path.read_text(encoding="utf-8") == text, "existing epoch plan differs")
        return
    temporary = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


try:
    import pointcept.utils.comm as comm
except ModuleNotFoundError as exc:
    if exc.name != "pointcept":
        raise
    comm = None

if comm is not None:
    from hop3d_extensions import GFS_VL_DualTeacherAccum_Trainer
    from pointcept.engines.train import TRAINERS
    from pointcept.datasets import build_dataset, collate_fn
    from pointcept.utils.events import EventStorage, ExceptionWriter

    @TRAINERS.register_module()
    class PDCATExtTrainer(GFS_VL_DualTeacherAccum_Trainer):
        """One shared implementation for C, A, B and A+B."""

        def __init__(self, cfg):
            _require(not cfg.get("evaluate", False), "validation loading is disabled")
            _require(all("Evaluator" not in str(hook.get("type", "")) and
                         "Tester" not in str(hook.get("type", ""))
                         for hook in cfg.get("hooks", [])), "evaluation hooks are disabled")
            _require(not cfg.get("resume", False), "use pdcat_resume_path, not the parent resume hook")
            _require(len(cfg.regis_train_list) == 1, "exactly one registration is required")
            _require(cfg.get("dual_teacher_accum_steps", 1) == 4 and
                     cfg.get("dual_teacher_expected_micro_batch", 2) == 2,
                     "micro-batch 2 / accumulation 4 is required")
            _require(cfg.get("max_optimizer_steps", 0) in (0, None),
                     "use pilot_optimizer_steps, not the parent step budget")
            self._pd_a = cfg.get("pdcat_enable_a", False)
            self._pd_b = cfg.get("pdcat_enable_b", False)
            self._pd_exposure_unit = cfg.get("pdcat_exposure_unit", "point_mass_v1")
            _require(self._pd_exposure_unit in EXPOSURE_UNITS, "unknown exposure unit")
            _require(isinstance(self._pd_a, bool) and isinstance(self._pd_b, bool), "A/B flags must be bool")
            self._pd_deadline = resolve_deadline(cfg.get("deadline_utc8"))
            self._pd_group_seconds = cfg.get("pdcat_max_group_seconds")
            _require(isinstance(self._pd_group_seconds, (float, int)) and
                     not isinstance(self._pd_group_seconds, bool) and
                     math.isfinite(self._pd_group_seconds) and self._pd_group_seconds > 0,
                     "pdcat_max_group_seconds must be a positive conservative budget")
            self._pd_pilot = cfg.get("pilot_optimizer_steps", 0)
            _require(isinstance(self._pd_pilot, int) and not isinstance(self._pd_pilot, bool) and
                     self._pd_pilot >= 0, "invalid pilot_optimizer_steps")
            self._pd_pilot_epochs = cfg.get("pdcat_pilot_epochs", 0)
            _require(isinstance(self._pd_pilot_epochs, int) and not isinstance(self._pd_pilot_epochs, bool) and
                     0 <= self._pd_pilot_epochs <= 80 and not (self._pd_pilot_epochs and self._pd_pilot),
                     "epoch and update pilot budgets must be explicit and mutually exclusive")
            _require(not self._pd_pilot_epochs or getattr(cfg.data, "pdcat_holdout", None) is not None,
                     "an epoch pilot requires an independent training-domain holdout")
            _require(not deadline_due(self._pd_deadline, datetime.now(timezone.utc), self._pd_group_seconds),
                     "deadline is too close to start")
            super().__init__(cfg)
            self._pd_updates = 0
            self._pd_skipped_updates = 0
            self._pd_holdout = None
            self._pd_max_observed_group_seconds = 0.0
            self._pd_stop = None
            self._pd_plan = None
            self._pd_exposure = {}
            self._pd_previous = None
            self._pd_confusion = np.zeros((5, 5), dtype=np.int64)
            self._pd_counts = {"known_instance": 0, "global_fallback": 0, "pseudo": 0}

        def _setup_dataset(self):
            ds = self.train_loader.dataset
            _require(type(ds).__name__ == "PDCATStrictTrainDataset", "strict training dataset required")
            _require(ds.nb_mix_blks == 3, "the existing three support slots are required")
            _require(ds.epoch == -1 and ds.support_plan is None, "dataset must start without a plan")
            self._pd_classes = list(range(len(ds.base_class_names), len(ds.classes)))
            _require(sorted(ds.class_records) == self._pd_classes, "registration misses a novel class")
            _require(len(ds.classes) == int(self.cfg.data.num_base_novels) and
                     len(ds.base_class_names) == int(self.cfg.data.num_bases), "class space mismatch")
            class_weight = self._dt_class_weight
            if class_weight is None:
                self._pd_class_weight = np.ones(len(ds.classes))
            elif isinstance(class_weight, dict):
                self._pd_class_weight = np.ones(len(ds.classes))
                for key, value in class_weight.items():
                    index = int(key)
                    _require(str(index) == str(key) and 0 <= index < len(ds.classes), "invalid weight class ID")
                    self._pd_class_weight[index] = value
            else:
                self._pd_class_weight = np.asarray(class_weight, dtype=np.float64)
            _require(len(_float_vector(self._pd_class_weight, "class weights", maximum=float("inf"))) ==
                     len(ds.classes), "class weight length mismatch")
            _require(not self.VLM_3D.training and all(not parameter.requires_grad
                                                       for parameter in self.VLM_3D.parameters()),
                     "VLM must be frozen and in evaluation mode")
            if self.cfg.get("enable_ogd", False):
                _require(getattr(self, "gradient_basis", None) is not None and
                         getattr(self, "phase1_params", None) is not None,
                         "OGD requested but its phase-1 basis is unavailable")
            self._pd_model = self._pd_quantiles = None
            self._pd_reliability_digest = None
            if self._pd_a:
                path = Path(self.cfg.get("pdcat_reliability_json", ""))
                raw = path.read_bytes()
                self._pd_reliability_digest = hashlib.sha256(raw).hexdigest()
                self._pd_model, self._pd_quantiles = reliability_from_payload(
                    json.loads(raw.decode("utf-8")), ds.support_sha256, ds.classes)
                _require(getattr(ds, "_instance_bank", None) is not None,
                         "A requires the budget-bound instance evidence bank")
                _require(sum(int(row.get("valid_count", 0)) for row in ds._instance_bank[1].values()) > 0,
                         "A instance evidence is globally invalid")
            contract = {key: self.cfg.get(key) for key in
                        ("model", "optimizer", "scheduler", "param_dicts", "ps_thresh",
                         "ai_thresh", "me_mode", "mix_prob", "weight", "vlm_3d_weight")}
            contract["train_data"] = self.cfg.data.train
            contract_digest = hashlib.sha256(json.dumps(contract, sort_keys=True, default=str,
                                                       ensure_ascii=False).encode("utf-8")).hexdigest()
            bank_hashes = {}
            for name in ("_bank", "_instance_bank"):
                bank = getattr(ds, name, None)
                bank_hashes[name] = (None if bank is None else
                                     hashlib.sha256((bank[0] / "manifest.json").read_bytes()).hexdigest())
            self._pd_identity = {"adapter_sha256": ds.adapter_sha256,
                                 "support_sha256": ds.support_sha256,
                                 "bank_manifest_sha256": bank_hashes,
                                 "training_contract_sha256": contract_digest,
                                 "class_names": list(ds.classes),
                                 "registration": ds.registration_name,
                                 "reliability_sha256": self._pd_reliability_digest,
                                 "a": self._pd_a, "b": self._pd_b,
                                 "exposure_unit": self._pd_exposure_unit,
                                 "dataset_length": len(ds), "loader_length": len(self.train_loader),
                                 "seed": self.cfg.seed, "amp": bool(self.cfg.enable_amp),
                                 "ogd": bool(self.cfg.get("enable_ogd", False)),
                                 "class_weight": self._pd_class_weight.tolist(),
                                 "noise_ids": list(self._dt_noise_ids or ()),
                                 "noise_weight": self._dt_noise_weight,
                                 "max_epoch": self.max_epoch,
                                 "pilot_epoch_prefix": self._pd_pilot_epochs,
                                 "batch_size": self.cfg.batch_size_per_gpu,
                                 "workers": self.cfg.num_worker_per_gpu,
                                 "loss_weights": [self.cfg.get(key, default) for key, default in
                                                  (("w_ce", 0.0), ("w_ce_bg", 0.0),
                                                   ("w_orth", 1.0), ("w_me", 0.0),
                                                   ("ce_confidence_thresh", 0.7))]}
            isolate_loader_rng(self.train_loader, self.cfg.seed)
            holdout_cfg = getattr(self.cfg.data, "pdcat_holdout", None)
            if holdout_cfg is not None:
                holdout = build_dataset(holdout_cfg)
                _require(type(holdout).__name__ == "PDCATTrainingHoldoutDataset" and len(holdout) > 0,
                         "an independent strict training-domain holdout is required")
                self._pd_holdout = torch.utils.data.DataLoader(
                    holdout, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn,
                    generator=torch.Generator().manual_seed(int(self.cfg.seed) + 9107))

        def _evaluate_training_holdout(self, epoch_complete=True):
            loader = getattr(self, "_pd_holdout", None)
            if loader is None:
                return
            from training_holdout_metrics import evaluate_training_holdout
            result = evaluate_training_holdout(
                self.model, loader, len(self.train_loader.dataset.classes),
                len(self.train_loader.dataset.base_class_names), int(self.cfg.seed) + 9107)
            result.update(epoch=self.epoch + 1, epoch_complete=epoch_complete,
                          optimizer_updates=self._pd_updates,
                          amp_skipped_updates=getattr(self, "_pd_skipped_updates", 0),
                          exposure_diagnostics=getattr(self, "_pd_exposure_diagnostics", None))
            folder = Path(self.cfg.save_path) / "training_holdout"
            folder.mkdir(exist_ok=True)
            path = folder / ("epoch_%04d.json" % (self.epoch + 1))
            _atomic_json(path, result, immutable=True)
            self.logger.info("PDCAT training holdout epoch=%d base_mIoU=%.6f base_CE=%.6f valid_points=%d",
                             self.epoch + 1, result["base_miou"], result["base_ce"], result["valid_points"])

        def _new_epoch_loader(self):
            old = self.train_loader
            dataset = old.dataset
            if not isinstance(dataset, _SupportPlanReplayDataset):
                dataset = _SupportPlanReplayDataset(dataset)
            kwargs = dict(dataset=dataset, batch_size=old.batch_size, sampler=old.sampler,
                          num_workers=old.num_workers, collate_fn=old.collate_fn,
                          pin_memory=old.pin_memory, drop_last=old.drop_last,
                          timeout=old.timeout, worker_init_fn=old.worker_init_fn,
                          generator=old.generator, persistent_workers=False)
            if old.num_workers:
                kwargs["prefetch_factor"] = old.prefetch_factor
                kwargs["multiprocessing_context"] = old.multiprocessing_context
            return torch.utils.data.DataLoader(**kwargs)

        def _publish_plan(self, epoch):
            ds = self.train_loader.dataset
            if not self._pd_b:
                _require(ds.epoch == -1 and ds.support_plan is None, "C dataset epoch must remain -1")
                return
            self._pd_plan = build_support_plan(ds.records, len(ds), ds.nb_mix_blks,
                                               epoch, int(self.cfg.seed), self._pd_previous)
            self._pd_plan["previous_exposure_diagnostics"] = getattr(self, "_pd_exposure_diagnostics", None)
            scope = hashlib.sha256(str(Path(self.cfg.save_path).resolve()).encode("utf-8")).hexdigest()[:16]
            path = Path(ds.adapter_root) / ".pdcat_plans" / scope / ("epoch_%04d.json" % epoch)
            _atomic_json(path, self._pd_plan, immutable=True)
            ds.support_plan = tuple(tuple(row) for row in self._pd_plan["samples"])
            ds.epoch = epoch
            self.logger.info("PDCAT support plan published before workers: %s", path)

        def before_epoch(self):
            ds = self.train_loader.dataset
            if self._pd_b:
                _require(self._pd_plan is not None and self._pd_plan["epoch"] == self.epoch and
                         ds.epoch == self.epoch and len(ds.support_plan) == len(ds),
                         "support plan epoch mismatch")
            else:
                _require(ds.epoch == -1 and ds.support_plan is None, "unexpected C dataset plan")
            super().before_epoch()

        def _record_exposure(self, source, target, final, weights):
            selected = np.isin(final, [2, 3])
            if not selected.any():
                return
            keys = np.column_stack((source[selected], target[selected], final[selected]))
            groups, inverse = np.unique(keys, axis=0, return_inverse=True)
            sums = np.bincount(inverse, weights=weights[selected])
            for (sid, cls, kind), weight in zip(groups, sums):
                key = (int(sid), int(cls))
                values = self._pd_exposure.setdefault(key, [0.0, 0.0])
                values[int(kind) - 2] += float(weight)

        def _exposure_summary(self):
            summary, self._pd_exposure_diagnostics = summarize_source_exposure(
                self._pd_classes, self._pd_exposure, getattr(self, "_pd_exposure_unit", "point_mass_v1"))
            return summary

        def _calibrate(self, data):
            captured = []
            def hook(module, args, output):
                captured.append(output)
            handle = self.VLM_3D.register_forward_hook(hook)
            try:
                target, pseudo, confidence = self.target_calibrate(data)
            finally:
                handle.remove()
            _require(len(captured) <= 1, "target calibration must call VLM at most once")
            if self._pd_a and bool(pseudo.any()):
                _require(len(captured) == 1 and isinstance(captured[0], dict),
                         "missing VLM output for pseudo reliability")
                logits = captured[0].get("seg_logits", captured[0].get("seg_scores"))
                _require(isinstance(logits, torch.Tensor), "missing VLM scores for pseudo reliability")
                _require(logits.ndim == 2 and logits.shape == (target.numel(), len(self._pd_class_weight)) and
                         bool(torch.isfinite(logits).all()), "VLM logits are not aligned to N points")
                labels = captured[0]["seg_preds"] if "seg_preds" in captured[0] else logits.argmax(dim=1)
                _require(isinstance(labels, torch.Tensor) and labels.shape == (target.numel(),) and
                         labels.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64) and
                         bool(((labels >= 0) & (labels < logits.shape[1])).all()), "invalid VLM seg_preds")
                probs = torch.softmax(logits.float(), dim=1)
                top = probs.topk(2, dim=1).values
                return target, pseudo, confidence, labels.long(), top[:, 0] - top[:, 1]
            return target, pseudo, confidence, None, None

        def run_step(self):
            data = self.comm_info["input_dict"]
            for key, value in data.items():
                if isinstance(value, torch.Tensor):
                    data[key] = value.cuda(non_blocking=True)
            required = ("coord", "color", "normal", "segment", "mask", "anchor_conf", "anchor_mask",
                        "ext_point_id", "ext_source_id", "ext_source_kind", "ext_epoch",
                        "ext_instance_label", "ext_instance_conf", "ext_instance_valid")
            for key in required:
                _require(key in data, "missing strict batch field: " + key)
            n = data["segment"].numel()
            _require(all(data[key].shape[0] == n for key in required), "strict batch fields not point aligned")
            expected_epoch = self.epoch if self._pd_b else -1
            _require(bool((data["ext_epoch"] == expected_epoch).all()), "prefetched batch epoch mismatch")
            ds = self.train_loader.dataset
            instance_label, instance_conf, instance_valid = validate_instance_evidence(
                _cpu(data["ext_instance_label"]), _cpu(data["ext_instance_conf"]),
                _cpu(data["ext_instance_valid"]), len(ds.classes))
            _int_vector(_cpu(data["ext_epoch"]), "ext_epoch", -1, max(self.epoch, 0))
            validate_point_identity(_cpu(data["ext_source_id"]), _cpu(data["ext_point_id"]),
                                    _cpu(data["ext_source_kind"]), _cpu(data["mask"]), ds.source_table)
            target, pseudo, confidence, sem, margin = self._calibrate(data)
            _require(target.ndim == pseudo.ndim == confidence.ndim == 1 and
                     target.numel() == pseudo.numel() == confidence.numel() == n,
                     "calibration outputs are not aligned to N points")
            target_np, pseudo_np = _cpu(target), _cpu(pseudo)
            final, masks, confusion = source_partitions(
                _cpu(data["segment"]), target_np, pseudo_np, _cpu(data["ext_source_kind"]),
                _cpu(data["anchor_mask"]), len(ds.base_class_names), len(ds.classes))
            self._pd_confusion += confusion
            r = None
            self._pd_counts["pseudo"] += int(pseudo_np.sum())
            if self._pd_a and pseudo_np.any():
                r, counts = pseudo_reliability(self._pd_model, self._pd_quantiles, target_np[pseudo_np],
                                               _cpu(sem)[pseudo_np], _cpu(margin)[pseudo_np],
                                               instance_label[pseudo_np], instance_conf[pseudo_np],
                                               instance_valid[pseudo_np], len(ds.classes))
                for key, value in counts.items():
                    self._pd_counts[key] += value
            _, normalized = point_weights(target_np, final, _cpu(data["anchor_conf"]),
                                           self._pd_class_weight, r if self._pd_a else None,
                                           self._dt_noise_ids or (), self._dt_noise_weight)
            self._record_exposure(_cpu(data["ext_source_id"]), target_np, final, normalized)
            with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
                output = self.model(data)
                logits = output.pop("seg_logits")
                proto_sim = output.pop("proto_sim", None)
                _require(logits.ndim == 2 and logits.shape == (n, len(ds.classes)), "student logits shape mismatch")
                valid = target != -1
                weights = torch.as_tensor(normalized, device=logits.device, dtype=logits.dtype)
                if bool(valid.any()):
                    seg_loss = (F.cross_entropy(logits[valid], target[valid].long(), reduction="none") *
                                weights[valid]).mean()
                else:
                    seg_loss = logits.sum() * 0.0
                ce_loss = logits.new_zeros(())
                if self.cfg.get("w_ce", 0.0) > 0 and bool(pseudo.any()):
                    threshold = self.cfg.get("ce_confidence_thresh", 0.7)
                    low = pseudo if threshold >= 1.0 else pseudo & (confidence < threshold)
                    if bool(low.any()):
                        ce_loss = self.compute_conditional_entropy_loss(logits, low)
                background = target == -1
                if self.cfg.get("w_ce_bg", 0.0) > 0 and bool(background.any()):
                    ce_loss = ce_loss + self.compute_conditional_entropy_loss(logits, background) * self.cfg.get("w_ce_bg", 0.0)
                orth_loss = logits.new_zeros(())
                if proto_sim is not None:
                    upper = torch.triu(torch.ones_like(proto_sim), diagonal=1)
                    orth_loss = torch.abs(proto_sim[upper == 1]).mean()
                me_loss = logits.new_zeros(())
                if self.cfg.get("w_me", 0.0) > 0:
                    me_loss = self.compute_marginal_entropy_loss(logits, mode=self.cfg.get("me_mode", "kl"))
                loss = (seg_loss + orth_loss * self.cfg.get("w_orth", 1.0) +
                        ce_loss * self.cfg.get("w_ce", 0.0) + me_loss * self.cfg.get("w_me", 0.0))
                output.update(seg_loss=seg_loss, orth_loss=orth_loss, ce_loss=ce_loss, me_loss=me_loss, loss=loss)
            if self._dt_micro_count == 0:
                self.optimizer.zero_grad()
            backward_loss = loss / self._dt_accum_steps
            if self.cfg.enable_amp:
                self.scaler.scale(backward_loss).backward()
            else:
                backward_loss.backward()
            self._dt_micro_count += 1
            if self._dt_micro_count == self._dt_accum_steps:
                project = (self.project_gradients_ogd if self.cfg.get("enable_ogd", False) and
                           getattr(self, "gradient_basis", None) is not None else None)
                stepped = optimizer_step(self.optimizer, self.scheduler,
                                         self.scaler if self.cfg.enable_amp else None, project)
                self._dt_micro_count = 0
                if stepped:
                    self._pd_updates += 1
                else:
                    self._pd_skipped_updates = getattr(self, "_pd_skipped_updates", 0) + 1
                if self._pd_pilot and self._pd_updates >= self._pd_pilot:
                    self._pd_stop = "pilot_complete"
            if self.cfg.empty_cache:
                torch.cuda.empty_cache()
            self.comm_info["model_output_dict"] = output

        def _save_checkpoint(self, status, epoch_complete):
            _require(self._dt_micro_count == 0, "checkpoint requires a complete accumulation boundary")
            started = datetime.now(timezone.utc)
            model_dir = Path(self.cfg.save_path) / "model"
            model_dir.mkdir(parents=True, exist_ok=True)
            suffix = "_pdcat_epoch_boundary.pth" if epoch_complete else "_pdcat_terminal.pth"
            path = model_dir / (self.regis_str + suffix)
            temporary = path.with_name(path.name + ".tmp-" + str(os.getpid()))
            loader_rng = self.train_loader.generator
            sampler_rng = getattr(self.train_loader.sampler, "generator", None)
            checkpoint = {"schema": "pdcat_checkpoint_v1", "status": status,
                          "epoch": self.epoch, "epoch_complete": epoch_complete,
                          "iteration": self.comm_info.get("iter", -1), "updates": self._pd_updates,
                          "amp_skipped_updates": getattr(self, "_pd_skipped_updates", 0),
                          "pilot_epoch_prefix": getattr(self, "_pd_pilot_epochs", 0),
                          "max_observed_group_seconds": getattr(self, "_pd_max_observed_group_seconds", 0.0),
                          "identity": self._pd_identity, "state_dict": self.model.state_dict(),
                          "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                          "scaler": self.scaler.state_dict() if self.scaler is not None else None,
                          "rng": capture_rng(include_cuda=True), "plan": self._pd_plan,
                          "exposure": self._pd_exposure,
                          "exposure_diagnostics": getattr(self, "_pd_exposure_diagnostics", None),
                          "previous_exposure": self._pd_previous,
                          "source_confusion": self._pd_confusion, "reliability_counts": self._pd_counts,
                          "best_metric_value": self.best_metric_value,
                          "vlm_novel_proto": self.vlm_novel_proto,
                          "gradient_basis": getattr(self, "gradient_basis", None),
                          "phase1_params": getattr(self, "phase1_params", None),
                          "loader_generator": None if loader_rng is None else loader_rng.get_state(),
                          "sampler_generator": None if sampler_rng is None else sampler_rng.get_state()}
            try:
                torch.save(checkpoint, str(temporary))
                os.replace(str(temporary), str(path))
            finally:
                if temporary.exists():
                    temporary.unlink()
            boundary = model_dir / (self.regis_str + "_pdcat_epoch_boundary.pth")
            manifest = {"status": status, "epoch": self.epoch, "epoch_complete": epoch_complete,
                        "full_80_epochs": bool(status == "full_complete" and self.epoch + 1 == 80),
                        "optimizer_steps": self._pd_updates, "checkpoint": str(path),
                        "amp_skipped_updates": getattr(self, "_pd_skipped_updates", 0),
                        "pilot_epoch_prefix": getattr(self, "_pd_pilot_epochs", 0),
                        "exposure_diagnostics": getattr(self, "_pd_exposure_diagnostics", None),
                        "group_budget_seconds": getattr(self, "_pd_group_seconds", None),
                        "max_observed_group_seconds": getattr(self, "_pd_max_observed_group_seconds", 0.0),
                        "epoch_boundary_checkpoint": str(boundary) if boundary.is_file() else None,
                        "resume_replays_partial_epoch": not epoch_complete,
                        "exact_resume_claimed": False, "reliability_counts": self._pd_counts,
                        "source_confusion": self._pd_confusion.tolist(),
                        "source_valid_counts": dict(zip(SOURCE_NAMES, self._pd_confusion.sum(axis=0).tolist())),
                        "valid_total": int(self._pd_confusion[:, 1:].sum()),
                        "ignored_total": int(self._pd_confusion[:, 0].sum()),
                        "checkpoint_started_at": started.isoformat(),
                        "checkpoint_started_before_deadline_buffer":
                            not deadline_due(self._pd_deadline, started, 0)}
            _atomic_json(model_dir / (self.regis_str + "_pdcat_manifest.json"), manifest)

        def _restore_checkpoint(self, path):
            try:
                checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
            except TypeError:  # PyTorch versions predating weights_only
                checkpoint = torch.load(str(path), map_location="cpu")
            _require(checkpoint.get("schema") == "pdcat_checkpoint_v1" and
                     checkpoint.get("identity") == self._pd_identity, "checkpoint identity mismatch")
            _require(checkpoint.get("epoch_complete") is True,
                     "mid-epoch resume is unsupported: sampler/prefetch state is not replayable")
            self.model.load_state_dict(checkpoint["state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.scheduler.load_state_dict(checkpoint["scheduler"])
            if self.scaler is not None:
                _require(checkpoint["scaler"] is not None, "AMP scaler state missing")
                self.scaler.load_state_dict(checkpoint["scaler"])
            else:
                _require(checkpoint["scaler"] is None, "checkpoint AMP setting mismatch")
            self._pd_updates = checkpoint["updates"]
            self._pd_skipped_updates = checkpoint.get("amp_skipped_updates", 0)
            self._pd_max_observed_group_seconds = checkpoint["max_observed_group_seconds"]
            self._pd_previous = checkpoint["previous_exposure"]
            self._pd_exposure_diagnostics = checkpoint.get("exposure_diagnostics")
            self.best_metric_value = checkpoint["best_metric_value"]
            device = next(self.model.parameters()).device
            self.vlm_novel_proto = checkpoint["vlm_novel_proto"].to(device)
            for name in ("gradient_basis", "phase1_params"):
                value = checkpoint[name]
                setattr(self, name, None if value is None else
                        {key: tensor.to(device) for key, tensor in value.items()})
            for key, generator in (("loader_generator", self.train_loader.generator),
                                   ("sampler_generator", getattr(self.train_loader.sampler, "generator", None))):
                state = checkpoint[key]
                _require((state is None) == (generator is None), "sampler RNG configuration changed")
                if generator is not None:
                    generator.set_state(state)
            restore_rng(checkpoint["rng"], include_cuda=True)
            self.start_epoch = checkpoint["epoch"] + 1

        def train(self):
            self.regis_str = self.cfg.regis_train_list[0]
            support_cfg = getattr(self.cfg.data, self.regis_str)
            _require(support_cfg.get("type") == "PDCATStrictSupportDataset", "strict support dataset required")
            support = build_dataset(support_cfg)
            support_loader = torch.utils.data.DataLoader(
                support, batch_size=1, shuffle=False, num_workers=self.cfg.num_worker_per_gpu,
                pin_memory=True, sampler=None, collate_fn=collate_fn)
            self.vlm_novel_proto = self.extract_3d_vlm_proto(support_loader)
            self.cfg.data.train.k_shot = self.cfg.k_shot
            self.cfg.data.train.seed = support_cfg["seed"]
            self.cfg.data.train.nb_mix_blks = self.cfg.nb_mix_blks
            self.train_loader = self.build_train_loader()
            _require(len(self.train_loader) % self._dt_accum_steps == 0, "incomplete accumulation epoch")
            self._setup_dataset()
            with EventStorage() as self.storage, ExceptionWriter():
                self.before_train()
                resume_path = self.cfg.get("pdcat_resume_path")
                if resume_path:
                    self._restore_checkpoint(resume_path)
                for self.epoch in range(self.start_epoch, self.max_epoch):
                    self._pd_exposure = {}
                    self._pd_confusion = np.zeros((5, 5), dtype=np.int64)
                    self._pd_counts = {"known_instance": 0, "global_fallback": 0, "pseudo": 0}
                    if deadline_due(self._pd_deadline, datetime.now(timezone.utc), self._pd_group_seconds):
                        self._pd_stop = "deadline_stop"
                        self._save_checkpoint(self._pd_stop, False)
                        break
                    self._publish_plan(self.epoch)
                    self.train_loader = self._new_epoch_loader()
                    self.model.train()
                    self.before_epoch()
                    if deadline_due(self._pd_deadline, datetime.now(timezone.utc), self._pd_group_seconds):
                        self._pd_stop = "deadline_stop"
                        self._save_checkpoint(self._pd_stop, False)
                        break
                    self.data_iterator = enumerate(self.train_loader)
                    completed = True
                    group_started = None
                    while True:
                        if self._dt_micro_count == 0:
                            if deadline_due(self._pd_deadline, datetime.now(timezone.utc), self._pd_group_seconds):
                                self._pd_stop = "deadline_stop"
                                completed = False
                                break
                            group_started = time.monotonic()
                        try:
                            iteration, batch = next(self.data_iterator)
                        except StopIteration:
                            break
                        self.comm_info["iter"], self.comm_info["input_dict"] = iteration, batch
                        self.before_step()
                        self.run_step()
                        self.after_step()
                        if self._dt_micro_count == 0:
                            elapsed = time.monotonic() - group_started
                            self._pd_max_observed_group_seconds = max(self._pd_max_observed_group_seconds, elapsed)
                            if group_budget_exceeded(elapsed, self._pd_group_seconds):
                                self._pd_stop = "group_budget_exceeded"
                            if self._pd_stop or deadline_due(
                                    self._pd_deadline, datetime.now(timezone.utc), self._pd_group_seconds):
                                self._pd_stop = self._pd_stop or "deadline_stop"
                                completed = (self._pd_stop == "pilot_complete" and
                                             iteration + 1 == len(self.train_loader))
                                break
                    if not completed:
                        if (self._pd_stop == "pilot_complete" and self._pd_a and
                                self._pd_counts["pseudo"] and not self._pd_counts["known_instance"]):
                            self._pd_stop = "reliability_unavailable"
                        self._save_checkpoint(self._pd_stop, False)
                        break
                    _require(self._dt_micro_count == 0, "epoch ended within accumulation group")
                    if self._pd_a and self._pd_counts["pseudo"] and not self._pd_counts["known_instance"]:
                        self._save_checkpoint("reliability_unavailable", False)
                        raise RuntimeError("all pseudo points fell back to global prior in this epoch")
                    self._pd_previous = self._exposure_summary()
                    self.logger.info("PDCAT source confusion=%s reliability=%s exposure=%s",
                                     self._pd_confusion.tolist(), self._pd_counts, self._pd_previous)
                    if deadline_due(self._pd_deadline, datetime.now(timezone.utc), self._pd_group_seconds):
                        self._pd_stop = "deadline_stop"
                        self._save_checkpoint(self._pd_stop, False)
                        break
                    self.after_epoch()
                    self._evaluate_training_holdout()
                    epoch_budget = getattr(self, "_pd_pilot_epochs", 0)
                    if epoch_budget and self.epoch + 1 >= epoch_budget:
                        self._pd_stop = "pilot_complete"
                    if self._pd_stop == "pilot_complete":
                        status = "pilot_complete"
                    elif self.epoch + 1 == self.max_epoch == 80:
                        status = "full_complete"
                    else:
                        status = "epoch_complete"
                    self._save_checkpoint(status, True)
                    if self._pd_stop == "pilot_complete":
                        break
                # Do not run evaluation-oriented after_train hooks in this pipeline.
                if comm.is_main_process() and self.writer is not None:
                    self.writer.close()
