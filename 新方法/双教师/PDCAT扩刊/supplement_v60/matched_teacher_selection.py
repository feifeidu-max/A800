"""Equal-anchor-budget teacher selection on an already aligned point pool.

Labels use base-first IDs in [0, num_classes); -1 means abstention. Outputs
contain only novel IDs or -1. Each source ID is a caller-defined scene or chunk.
The instance-group cap is shared by all modes, including semantic selection.
"""

import hashlib
import json
from numbers import Integral

import numpy as np


_MODES = ("semantic", "instance", "consensus")


def _integer_option(name, value, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError("{} must be an integer >= {}".format(name, minimum))
    return int(value)


def _integer_array(name, value, size):
    array = np.asarray(value)
    if array.ndim != 1 or (size is not None and array.size != size):
        raise ValueError("{} must be a 1-D array aligned with the point pool".format(name))
    if array.size and array.dtype.kind not in "iu":
        raise ValueError("{} must contain integers".format(name))
    return array


def _mask(name, value, size):
    array = np.asarray(value)
    if array.ndim != 1 or array.size != size:
        raise ValueError("{} must be a 1-D array aligned with the point pool".format(name))
    if array.size and (array.dtype.kind not in "biu" or np.any((array != 0) & (array != 1))):
        raise ValueError("{} must contain only boolean or 0/1 values".format(name))
    return array.astype(bool, copy=False)


def _source_id(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (str, Integral)):
        raise ValueError("source_ids must contain non-missing integer or string IDs")
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("source_ids must not contain empty IDs")
        return value
    return int(value)


def select_matched_teacher_anchors(
    semantic_labels, instance_labels, instance_valid, input_segment, native_mask,
    source_ids, point_ids, instance_ids, *, num_classes, num_base=12,
    per_source_class_cap=4096, per_instance_class_cap=2048, seed=20261127
):
    """Return three int16 anchor arrays and a JSON-serializable diagnostic report.

    Only native, unlabeled points with two non-abstaining valid predictions and
    a valid instance prediction enter the shared pool. Base predictions may be
    present in that pool but never produce anchors. Every native, unlabeled valid
    instance prediction requires a nonnegative instance ID, even if the semantic
    teacher abstains. Point IDs must be unique and nonnegative within each source
    in the shared pool. Priority is SHA-256 of [seed, source_id, point_id]; no
    labels, scores, ground truth or RNG are used.
    """
    num_classes = _integer_option("num_classes", num_classes, 1)
    num_base = _integer_option("num_base", num_base, 0)
    source_cap = _integer_option("per_source_class_cap", per_source_class_cap, 0)
    instance_cap = _integer_option("per_instance_class_cap", per_instance_class_cap, 0)
    if num_base > num_classes or num_classes > 32768:
        raise ValueError("require 0 <= num_base <= num_classes <= 32768 for int16 output")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer")
    seed = int(seed)

    semantic = _integer_array("semantic_labels", semantic_labels, None)
    n = semantic.size
    instance = _integer_array("instance_labels", instance_labels, n)
    segment = _integer_array("input_segment", input_segment, n)
    groups = _integer_array("instance_ids", instance_ids, n)
    valid = _mask("instance_valid", instance_valid, n)
    native = _mask("native_mask", native_mask, n)
    for name, labels in (("semantic_labels", semantic), ("instance_labels", instance)):
        if np.any((labels < -1) | (labels >= num_classes)):
            raise ValueError("{} must be -1 or in [0, num_classes)".format(name))
    if np.any(groups < -1):
        raise ValueError("instance_ids must be -1 or nonnegative")

    sources = np.asarray(source_ids)
    points = np.asarray(point_ids)
    for name, array in (("source_ids", sources), ("point_ids", points)):
        if array.ndim != 1 or array.size != n:
            raise ValueError("{} must be a 1-D array aligned with the point pool".format(name))
    sources = [_source_id(value) for value in sources]
    gate = native & (segment == -1)
    valid_instance = gate & valid & (instance >= 0)
    if np.any(valid_instance & (groups < 0)):
        raise ValueError("every native-unlabeled valid instance prediction requires a nonnegative instance_id")
    common = valid_instance & (semantic >= 0)

    # Include all caller sources with native unlabeled points, even if their
    # common pool is empty, and all novel classes, even if no mode predicts one.
    gate_sources = {sources[i] for i in np.flatnonzero(gate)}
    ordered_sources = sorted(gate_sources, key=lambda s: (0, s) if isinstance(s, int) else (1, s))
    candidates = {}
    seen = set()
    for index in np.flatnonzero(common):
        point = points[index]
        if isinstance(point, np.generic):
            point = point.item()
        if isinstance(point, bool) or not isinstance(point, Integral) or point < 0:
            raise ValueError("common-pool point_ids must be nonnegative integers")
        source, point = sources[index], int(point)
        identity = (source, point)
        if identity in seen:
            raise ValueError("duplicate common-pool (source_id, point_id)")
        seen.add(identity)
        key = json.dumps([seed, source, point], ensure_ascii=True, separators=(",", ":"))
        priority = hashlib.sha256(key.encode("ascii")).digest()
        entry = (priority, point, int(index), int(groups[index]))
        sem_label, inst_label = int(semantic[index]), int(instance[index])
        for mode, label in (("semantic", sem_label), ("instance", inst_label),
                            ("consensus", sem_label if sem_label == inst_label else -1)):
            if label >= num_base:
                candidates.setdefault((source, label, mode), []).append(entry)

    anchors = {mode: np.full(n, -1, dtype=np.int16) for mode in _MODES}
    totals = {mode: {"before_caps": 0, "after_caps": 0, "selected": 0} for mode in _MODES}
    strata, unmatched = [], []
    for source in ordered_sources:
        for label in range(num_base, num_classes):
            before, after, kept = {}, {}, {}
            for mode in _MODES:
                entries = candidates.get((source, label, mode), [])
                before[mode] = len(entries)
                selected, per_instance = [], {}
                for entry in sorted(entries):
                    if len(selected) >= source_cap:
                        break
                    group = entry[3]
                    if per_instance.get(group, 0) >= instance_cap:
                        continue
                    selected.append(entry)
                    per_instance[group] = per_instance.get(group, 0) + 1
                kept[mode] = selected
                after[mode] = len(selected)
            quota = min(after.values())
            for mode in _MODES:
                for entry in kept[mode][:quota]:
                    anchors[mode][entry[2]] = label
                totals[mode]["before_caps"] += before[mode]
                totals[mode]["after_caps"] += after[mode]
                totals[mode]["selected"] += quota
            strata.append({"source_id": source, "label": label, "before_caps": before,
                           "after_caps": after, "quota": quota})
            if quota == 0:
                unmatched.append({"source_id": source, "label": label})

    report = {
        "quota_scope": "post_transform_native_gate_common_teacher_pool",
        "interpretation": "这是以共有覆盖为条件的诊断和输入控制，不代表全场景教师独立覆盖率，也不能证明学生模型收益。",
        "source_unit": "每个不同的 source_id 是调用方指定的一个场景或数据块。",
        "common_pool_definition": "原生点且未标注，两个预测均非弃权且实例预测有效；base 预测计入覆盖但不输出锚点。",
        "priority": "对 JSON [seed, source_id, point_id] 计算 SHA-256，优先级相同时按 point_id 排序。",
        "instance_cap_scope": "所有模式（包括语义模式）均按 source_id、预测类别和 instance_id 限制密度。",
        "unmatched_strata_definition": "所有零配额的来源与 novel 类别组合，包括没有任何预测的组合。",
        "common_pool_size": int(np.count_nonzero(common)),
        "native_unlabeled_pool_size": int(np.count_nonzero(gate)),
        "num_classes": num_classes,
        "num_base": num_base,
        "per_source_class_cap": source_cap,
        "per_instance_class_cap": instance_cap,
        "seed": seed,
        "mode_totals": totals,
        "strata": strata,
        "unmatched_strata": unmatched,
    }
    return anchors, report
