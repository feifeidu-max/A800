"""仅用注册 tuple 构造 parent 隔离的支持内部开发折；纯标准库、无标签读取。

默认生成同目录 support_folds_k5_trial1.json（独占创建，不覆盖）。
--check 只读重建并验证现有产物；--self-test 在内存中测试不变量和拒绝路径。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

ROOT = Path(__file__).resolve().parents[1]
ENTRY_FIELDS = frozenset(("scene", "parent_scene", "chunk", "relative_path",
                          "raw_class_id", "internal_class_id", "shot", "trial"))
MANIFEST_FIELDS = frozenset(("shot", "trial", "seed", "entries", "entry_count",
    "parent_scene_count", "train_scene_count", "val_scene_count", "train_val_overlap",
    "within_class_parent_repeats", "registration_sha256", "train_split_sha256",
    "val_split_sha256", "protocol_sha256", "shot_unit", "labels_opened", "gpu_used",
    "manifest_sha256"))
CLASSES = tuple(range(12, 30))
FOLDS = tuple(range(3))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def without(value, key):
    return {k: v for k, v in value.items() if k != key}


def text_hash(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def stable_key(seed, *parts):
    return digest([seed, *parts])


def validate_registration(manifest, spec):
    require(set(manifest) == MANIFEST_FIELDS, "注册清单顶层字段不在白名单内")
    require(manifest["manifest_sha256"] == digest(without(manifest, "manifest_sha256")),
            "注册清单 canonical 自校验失败")
    require((manifest["shot"], manifest["trial"], manifest["seed"]) == (5, 1, 10),
            "本产物只绑定官方 k5/trial1/seed10，禁止重选划分 seed")
    require(manifest["labels_opened"] is False and manifest["gpu_used"] is False,
            "需要无标签编译的注册清单")
    require(manifest["train_val_overlap"] == [] and manifest["val_scene_count"] == 50,
            "官方 train/query 隔离声明不符")
    require(manifest["protocol_sha256"] == spec["protocol_sha256"], "协议哈希不匹配")
    require(spec["internal_classes"] == 30 and spec["evaluation_novel_classes"] == 18
            and spec["evaluation_base_classes"] == 7, "类别空间不符")
    require(spec["first_shot"] == 5 and spec["first_trial"] == 1
            and spec["evaluation"]["original_scenes"] == 50, "执行身份不符")
    entries = manifest["entries"]
    require(len(entries) == manifest["entry_count"] == spec["support_cache"]["entries"] == 90,
            "必须保留全部 90 个注册条目")
    raw_to_internal, paths, tuples = {}, set(), set()
    for item in entries:
        require(set(item) == ENTRY_FIELDS, "条目含白名单之外的字段（不接受点标签/特征）")
        for field in ("raw_class_id", "internal_class_id", "chunk", "shot", "trial"):
            require(type(item[field]) is int, "注册数值字段必须为整数")
        rel = PurePosixPath(item["relative_path"])
        match = re.fullmatch(r"([0-9a-f]{10})_(\d+)", rel.name)
        require(len(rel.parts) == 2 and rel.parts[0] == "train_grid1mm_chunk6x6_stride3x3"
                and str(rel) == item["relative_path"] and match is not None,
                "只接受规范的官方 train chunk 路径")
        require(item["scene"] == rel.name and item["parent_scene"] == match.group(1)
                and item["chunk"] == int(match.group(2)), "chunk/parent 与路径不一致")
        require(item["internal_class_id"] in CLASSES and (item["shot"], item["trial"]) == (5, 1),
                "未授权类别或混合 shot/trial")
        key = (item["relative_path"], item["raw_class_id"])
        require(key not in tuples and item["relative_path"] not in paths, "重复注册条目")
        tuples.add(key)
        paths.add(item["relative_path"])
        raw = item["raw_class_id"]
        require(raw_to_internal.setdefault(raw, item["internal_class_id"]) == item["internal_class_id"],
                "raw/internal 映射不一致")
    require(len(raw_to_internal) == 18 and len(set(raw_to_internal.values())) == 18,
            "raw/internal 映射必须一一对应")
    require(Counter(e["internal_class_id"] for e in entries) == {c: 5 for c in CLASSES},
            "每类必须恰好 5 个注册条目")
    require(len({e["parent_scene"] for e in entries}) == manifest["parent_scene_count"] == 78,
            "父场景总数必须为 78")
    repeats = {str(raw): 5 - len({e["parent_scene"] for e in entries if e["raw_class_id"] == raw})
               for raw in raw_to_internal}
    require({k: v for k, v in repeats.items() if v} == manifest["within_class_parent_repeats"],
            "同类父场景重复声明不符")
    return sorted((dict(e) for e in entries), key=lambda e: (e["relative_path"], e["raw_class_id"]))


def match_low_folds(counts, seed):
    """每类选一个 val=1 的折；每折恰好 6 类，其余 12 类 val=2。容量匹配。"""
    allowed = {c: sorted((f for f in FOLDS if counts[c][f] <= 1),
                        key=lambda f: stable_key(seed, "low-fold", c, f)) for c in CLASSES}
    owners = {}

    def augment(c, seen):
        for f in allowed[c]:
            for slot in range(6):
                key = (f, slot)
                if key in seen:
                    continue
                seen.add(key)
                if key not in owners or augment(owners[key], seen):
                    owners[key] = c
                    return True
        return False

    for c in sorted(CLASSES, key=lambda c: (len(allowed[c]), stable_key(seed, "class", c))):
        if not augment(c, set()):
            return None
    return {c: f for (f, _), c in owners.items()}


def solve_partition(entries, seed):
    """精确回溯共享父场景；容量匹配补齐单条目父场景，不做随机重试。"""
    groups = defaultdict(list)
    for e in entries:
        groups[e["parent_scene"]].append(e)
    shared = sorted((p for p in groups if len(groups[p]) > 1), key=lambda p: (
        -max(Counter(e["internal_class_id"] for e in groups[p]).values()),
        -len(groups[p]), stable_key(seed, "parent", p)))
    weights = {p: Counter(e["internal_class_id"] for e in groups[p]) for p in shared}
    counts = {c: [0, 0, 0] for c in CLASSES}
    savings, assignment = [0, 0, 0], {}
    search_nodes = 0

    def visit(index):
        nonlocal search_nodes
        search_nodes += 1
        if index == len(shared):
            if savings != [4, 4, 4]:
                return None
            low_folds = match_low_folds(counts, seed)
            if low_folds is None:
                return None
            result = dict(assignment)
            for c in CLASSES:
                singles = sorted((p for p in groups if len(groups[p]) == 1
                                  and groups[p][0]["internal_class_id"] == c),
                                 key=lambda p: stable_key(seed, "singleton", p))
                cursor = 0
                for f in sorted(FOLDS, key=lambda f: stable_key(seed, "fill", c, f)):
                    needed = (1 if low_folds[c] == f else 2) - counts[c][f]
                    require(needed >= 0, "负容量")
                    for p in singles[cursor:cursor + needed]:
                        result[p] = f
                    cursor += needed
                require(cursor == len(singles), "单条目父场景未恰好用尽")
            return result
        parent = shared[index]
        saved = len(groups[parent]) - 1
        for f in sorted(FOLDS, key=lambda f: (savings[f], stable_key(seed, "branch", parent, f))):
            if savings[f] + saved > 4 or any(counts[c][f] + n > 2 for c, n in weights[parent].items()):
                continue
            assignment[parent] = f
            savings[f] += saved
            for c, n in weights[parent].items():
                counts[c][f] += n
            result = visit(index + 1)
            if result is not None:
                return result
            for c, n in weights[parent].items():
                counts[c][f] -= n
            savings[f] -= saved
            del assignment[parent]
        return None

    assignment = visit(0)
    require(assignment is not None, "精确均衡 3-fold 无解；拒绝静默降级或拆分父场景")
    require(set(assignment) == set(groups), "未覆盖全部父场景")
    return assignment, {"shared_parent_groups": len(shared), "singleton_parent_groups": len(groups) - len(shared),
                        "search_nodes": search_nodes}


def five_fold_certificate(entries):
    certificate = []
    for c in CLASSES:
        items = [e for e in entries if e["internal_class_id"] == c]
        parents = Counter(e["parent_scene"] for e in items)
        if len(parents) < 5:
            certificate.append({"internal_class_id": c, "raw_class_id": items[0]["raw_class_id"],
                "distinct_parents": len(parents), "required_nonempty_val_folds": 5,
                "repeated_parents": [{"parent_scene": p, "registered_entry_ids": sorted(
                    e["relative_path"] for e in items if e["parent_scene"] == p)}
                    for p, n in sorted(parents.items()) if n > 1]})
    require(bool(certificate), "本注册清单应包含 5-fold 不可行证据")
    return certificate


def make_artifact(manifest, spec, target_data_hash, generator_hash):
    entries = validate_registration(manifest, spec)
    assignment, stats = solve_partition(entries, manifest["seed"])
    folds = []
    for f in FOLDS:
        val = [e for e in entries if assignment[e["parent_scene"]] == f]
        train = [e for e in entries if assignment[e["parent_scene"]] != f]
        fold = {"fold_id": f + 1, "train_entry_ids": [e["relative_path"] for e in train],
            "val_entry_ids": [e["relative_path"] for e in val],
            "train_parents": sorted({e["parent_scene"] for e in train}),
            "val_parents": sorted({e["parent_scene"] for e in val}),
            "train_entry_count": len(train), "val_entry_count": len(val),
            "train_parent_count": len({e["parent_scene"] for e in train}),
            "val_parent_count": len({e["parent_scene"] for e in val}),
            "class_counts": {str(c): {"raw_class_id": next(e["raw_class_id"] for e in entries
                                  if e["internal_class_id"] == c),
                "train": sum(e["internal_class_id"] == c for e in train),
                "val": sum(e["internal_class_id"] == c for e in val)} for c in CLASSES}}
        fold["fold_sha256"] = digest(fold)
        folds.append(fold)
    result = {"schema": "parent_isolated_support_development_folds_v1", "shot": 5, "trial": 1,
        "partition_seed": manifest["seed"], "n_folds": 3,
        "entry_id_definition": "relative_path (unique in this registration; equals cache entry_id)",
        "authorized_tuple_definition": ["relative_path", "raw_class_id"],
        "canonical_hash_rule": "SHA256 UTF-8 JSON: sort_keys=True, ensure_ascii=False, separators=(',',':'), allow_nan=False; omit only root canonical_sha256",
        "input_binding": {"registration_manifest": "evidence/target_k5_trial1_manifest.json",
            "registration_manifest_sha256": manifest["manifest_sha256"],
            "registration_full_canonical_sha256": digest(manifest),
            "registration_sha256": manifest["registration_sha256"],
            "registered_tuple_sha256": digest(entries),
            "train_split_sha256": manifest["train_split_sha256"],
            "query_split_sha256": manifest["val_split_sha256"],
            "protocol_sha256": manifest["protocol_sha256"],
            "execution_spec_canonical_sha256": digest(spec),
            "source_checkpoint_sha256": spec["source_checkpoint_sha256"],
            "source_config_sha256": spec["source_config_sha256"],
            "target_data_py_lf_sha256": target_data_hash,
            "generator_py_lf_sha256": generator_hash},
        "algorithm": {"name": "exact_shared_parent_dfs_then_capacity_matching_v1",
            "ordering": "SHA256([registered_seed, role, identity]); no random retries",
            "class_val_pattern": [1, 2, 2], "val_entries_per_fold": 30,
            "val_parents_per_fold": 26, "parent_assignment": dict(sorted(assignment.items())),
            "search": stats,
            "optimality": "5/3 has integer spread >=1; achieved 1,2,2 for every class. 90/3=30 entries and 78/3=26 parents achieved exactly."},
        "five_fold": {"status": "infeasible_under_exact_once_coverage_and_every_class_in_every_fold",
            "proof": "A parent must occur in exactly one validation fold. Each witnessed class has only 4 distinct parents, so at most 4 folds can contain it. A within-class pair also cannot be split into five single-entry validation sets.",
            "witnesses": five_fold_certificate(entries)},
        "registered_entries": [{"entry_id": e["relative_path"],
            "authorized_tuple": [e["relative_path"], e["raw_class_id"]], **e} for e in entries],
        "folds": folds,
        "verification": {"entries": 90, "parents": 78, "classes": 18,
            "validation_occurrences_per_entry": 1, "training_occurrences_per_entry": 2,
            "minimum_train_entries_per_class": 3, "minimum_val_entries_per_class": 1,
            "all_other_registered_support_is_train": True, "parent_overlap_per_fold": 0},
        "development_budget": {"initialization_seeds": spec["initialization_seeds"],
            "steps_per_train_entry": spec["head_training"]["steps_per_entry"],
            "optimizer_steps_per_fold_per_seed": 60 * spec["head_training"]["steps_per_entry"],
            "positive_points_per_step": spec["head_training"]["positive_points_per_entry"],
            "unlabelled_points_per_step": spec["head_training"]["unlabelled_points_per_entry"],
            "same_folds_budget_and_sampling_for_all_candidates": True},
        "information_boundary": {"generator_reads": ["registration metadata", "execution specification", "target_data.py source", "generator source"],
            "training_requires_both_entry_and_parent_whitelists": True,
            "heldout_parent_geometry_and_unlabelled_points_excluded_from_training": True,
            "validation_supervision": "existing cached authorized positives only; no new annotation reads",
            "unlabelled_source_consistency": "proxy only, never measured base accuracy",
            "partial_support_metrics": "full30 positive classification accuracy and CE; no IoU or HM"},
        "formal_confirmation": {"train_registered_entries": 90, "fixed_query_scenes": 50,
            "query_previously_seen": True, "query_may_select_candidates": False,
            "cross_trial_supports_are_not_independent_query_sets": True,
            "one_shot_policy": "transfer only fixed k5 hyperparameters; reset source/head and use only registered k1 support"}}
    result["canonical_sha256"] = digest(result)
    verify_artifact(result, entries)
    return result


def verify_artifact(result, entries):
    require(result["canonical_sha256"] == digest(without(result, "canonical_sha256")), "产物自哈希不符")
    lookup = {e["relative_path"]: e for e in entries}
    universe = set(lookup)
    val_seen, train_seen = Counter(), Counter()
    require(len(result["folds"]) == 3, "折数不符")
    for fold in result["folds"]:
        require(fold["fold_sha256"] == digest(without(fold, "fold_sha256")), "折自哈希不符")
        train, val = fold["train_entry_ids"], fold["val_entry_ids"]
        require(len(train) == len(set(train)) == 60 and len(val) == len(set(val)) == 30, "重复或错数条目")
        require(set(train).isdisjoint(val) and set(train) | set(val) == universe, "条目遗漏或交叉")
        tp = {lookup[x]["parent_scene"] for x in train}
        vp = {lookup[x]["parent_scene"] for x in val}
        require(tp.isdisjoint(vp) and len(tp) == 52 and len(vp) == 26, "父场景泄漏或不均衡")
        require(sorted(tp) == fold["train_parents"] and sorted(vp) == fold["val_parents"], "父场景白名单不符")
        for c in CLASSES:
            nt = sum(lookup[x]["internal_class_id"] == c for x in train)
            nv = sum(lookup[x]["internal_class_id"] == c for x in val)
            require(nt in (3, 4) and nv in (1, 2) and nt + nv == 5, "类别留出不符")
            require((fold["class_counts"][str(c)]["train"], fold["class_counts"][str(c)]["val"]) == (nt, nv),
                    "classcounts 不符")
        train_seen.update(train)
        val_seen.update(val)
    require(val_seen == {x: 1 for x in universe} and train_seen == {x: 2 for x in universe}, "覆盖不符")


def self_test(manifest, spec, result, data_hash, generator_hash):
    reversed_manifest = deepcopy(manifest)
    reversed_manifest["entries"].reverse()
    reversed_manifest["manifest_sha256"] = digest(without(reversed_manifest, "manifest_sha256"))
    reordered = make_artifact(reversed_manifest, spec, data_hash, generator_hash)
    require(reordered["folds"] == result["folds"], "输入条目排列影响划分")
    bad = deepcopy(manifest)
    bad["entries"][0]["segment"] = [1]
    bad["manifest_sha256"] = digest(without(bad, "manifest_sha256"))
    try:
        validate_registration(bad, spec)
    except ValueError:
        pass
    else:
        raise AssertionError("未拒绝验证标签字段")
    bad_result = deepcopy(result)
    fold = bad_result["folds"][0]
    a, b = fold["train_entry_ids"][0], fold["val_entry_ids"][0]
    fold["train_entry_ids"][0], fold["val_entry_ids"][0] = b, a
    fold["fold_sha256"] = digest(without(fold, "fold_sha256"))
    bad_result["canonical_sha256"] = digest(without(bad_result, "canonical_sha256"))
    try:
        verify_artifact(bad_result, manifest["entries"])
    except ValueError:
        pass
    else:
        raise AssertionError("未拒绝被重新签名的非法划分")
    require(len(result["five_fold"]["witnesses"]) == 3, "5-fold 证据异常")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "evidence/target_k5_trial1_manifest.json")
    parser.add_argument("--execution-spec", type=Path, default=ROOT / "execution_spec_gpu.json")
    parser.add_argument("--target-data", type=Path, default=ROOT / "target_data.py")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("support_folds_k5_trial1.json"))
    parser.add_argument("--check", action="store_true", help="仅内存重建并验证已有产物，不写文件")
    parser.add_argument("--self-test", action="store_true", help="额外运行内存中的边界测试")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    spec = json.loads(args.execution_spec.read_text(encoding="utf-8"))
    data_hash, generator_hash = text_hash(args.target_data), text_hash(__file__)
    result = make_artifact(manifest, spec, data_hash, generator_hash)
    if args.self_test:
        self_test(manifest, spec, result, data_hash, generator_hash)
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.check:
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        verify_artifact(saved, manifest["entries"])
        require(saved == result, "与当前输入的确定性重建不一致")
        require(args.out.read_bytes() == serialized.encode("utf-8"), "序列化字节不一致")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(serialized)
    print(json.dumps({"mode": "check" if args.check else "created", "canonical_sha256": result["canonical_sha256"],
        "folds": [{k: f[k] for k in ("fold_id", "train_entry_count", "val_entry_count",
                 "train_parent_count", "val_parent_count")} for f in result["folds"]],
        "five_fold_witnesses": result["five_fold"]["witnesses"], "search": result["algorithm"]["search"],
        "self_test": "passed" if args.self_test else "not_requested"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
