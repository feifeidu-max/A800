#!/usr/bin/env python3
"""Build the fresh local HOP3D-readout transfer bundle.

The original four-setting bundle is read-only.  This builder copies its
unchanged runtime modules, patches only the source-root constants, the HOP3D
trainer/dataset assertions and the nine-file source SHA table, and records the
new checkpoint/config/support/geometry identity in a new ledger and manifest.
No target is ever overwritten: the output root and every output file must be
new.
"""
import argparse
import ast
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
RECOVERY = PACKAGE.parent
ORIGINAL_BUNDLE = (RECOVERY / "20261118_server_recovery_package_a2" /
                   "payload" / "raw_four_settings")
DEFAULT_EQUIVALENCE = RECOVERY / "20261123_hop3d_source_equivalence_v1.json"
DEFAULT_SUPPLEMENT = (PACKAGE.parent.parent / "实验记录" / "20261123_hop3d_transfer" /
                      "HOP3D读出迁移_配置适配补充_v2.md")
DEFAULT_VISUALIZATION_EVIDENCE = (RECOVERY / "20261123_hop3d_visualization_alias_a1" /
                                  "stdout.txt")

KEY_SOURCES = (
    "pointcept/datasets/defaults.py",
    "pointcept/datasets/transform.py",
    "pointcept/datasets/utils.py",
    "pointcept/models/default.py",
    "pointcept/engines/test.py",
    "pointcept/datasets/scannet.py",
    "pointcept/datasets/scannetpp.py",
    "pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py",
    "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py",
)
TRAIN_TYPES = {
    "sc200": "ScanNet200Dataset_REGISTrain",
    "scpp": "ScanNetPPDataset_REGISTrain",
}
ALLOWED_TRAINERS = ("GFS_VL_Trainer", "GFS_VL_DualTeacherAccum_Trainer")
CONFIG_OVERRIDES = {
    # Sole v2 adapter: the sealed HOP3D checkpoint config uses the visualization
    # dataset alias for the test split.  The geometry-only parent pops `type`
    # before construction, so this alias is metadata-only.  AST verification
    # below proves the literal occurs exactly once at data.test.type and only
    # that literal changes.
    "sc200_k5_r1": {
        "field": "data.test.type",
        "before": "ScanNet200Dataset_TEST_vis",
        "after": "ScanNet200Dataset_TEST",
    },
}
CLASS_COUNTS = {"sc200": (57, 12), "scpp": (30, 12)}
NOVEL_COUNTS = {"sc200": 45, "scpp": 18}
DEFAULT_PATHS = {
    "/datasets/public/ScanNet200": "/chencen005/server_management/datasets/public/ScanNet200",
    "/datasets/public/ScanNetpp": "/chencen005/server_management/datasets/public/ScanNetpp",
}
HEX = re.compile(r"[0-9a-f]{64}\Z")
FORBIDDEN_CONFIG = re.compile(
    r"(?i)\b(anchor|dual_teacher_strict|dual_teacher_target_dir|dual_teacher_manifest)\b")
PINS = {
    "joint_inference/feature_io.py": "1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360",
    "joint_inference/build_memory.py": "6773fd9687cbfb0eb25a02c00b74f9f39839cdf8595d3f01e79436be82f83c37",
    "scannetpp_raw/feature_io.py": "759cd0ed999708274fa906b631c514dc67190c66860e84ad6ed244911b609f63",
}
UNCHANGED_CODE = (
    "joint_inference/build_memory.py",
    "joint_inference/feature_io.py",
    "scannetpp_raw/run.py",
    "scannetpp_raw/evaluate.py",
    "scannetpp_raw/operators.py",
    "scannetpp_raw/support.py",
    "scannetpp_raw/runtime.py",
)
PATCHED_CODE = (
    "scannetpp_raw/common.py",
    "scannetpp_raw/feature_io.py",
    "scannetpp_raw/source_io.py",
)


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def canonical_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def read_json_unique(path):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            need(key not in out, "duplicate JSON key: " + str(key))
            out[key] = value
        return out
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda value: (_ for _ in ()).throw(
                             ValueError("nonfinite JSON")))


def write_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if isinstance(data, bytes) else "w"
    kwargs = {} if isinstance(data, bytes) else {"encoding": "utf-8", "newline": "\n"}
    with path.open("xb", **kwargs) as stream:
        stream.write(data)
        stream.flush()


def write_json_new(path, value):
    write_new(path, canonical_bytes(value))


def map_path(value, mapping):
    for old, new in mapping.items():
        if value == old:
            return new
        if value.startswith(old + "/"):
            return new + value[len(old):]
    return value


def _span(text, node):
    lines = text.splitlines(keepends=True)
    start = min([d.lineno for d in getattr(node, "decorator_list", [])] or [node.lineno]) - 1
    return lines[:start], lines[start:node.end_lineno], lines[node.end_lineno:]


def replace_assign(text, name, new_source):
    tree = ast.parse(text)
    nodes = [node for node in tree.body if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)]
    need(len(nodes) == 1, "expected exactly one module assignment for " + name)
    prefix, _, suffix = _span(text, nodes[0])
    new_source = new_source.rstrip("\n") + "\n"
    result = "".join(prefix) + new_source + "".join(suffix)
    compile(result, "<patched:%s>" % name, "exec")
    return result


def replace_function(text, name, new_source):
    tree = ast.parse(text)
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    need(len(nodes) == 1, "expected exactly one module function for " + name)
    prefix, _, suffix = _span(text, nodes[0])
    new_source = new_source.strip("\n") + "\n"
    result = "".join(prefix) + new_source + "".join(suffix)
    compile(result, "<patched:%s>" % name, "exec")
    return result


NEW_CONFIG_CHECKS = '''def _config_checks(extractor, entry):
    """Accept only the sealed HOP3D REGISTrain configuration.

    The sealed ledger declares the exact trainer type per checkpoint.  Two
    trainer types occur in the HOP3D reproduction; the shared accumulation
    trainer is accepted only because the training dataset is REGISTrain and no
    anchor / dual-teacher dataset fields exist.  HOP3D-native VLM calibration,
    entropy and orthogonality terms are not inspected or disabled here.
    """
    cfg = extractor.cfg
    regis = entry["regis"]
    shot = entry["shot"]
    expected_train = "ScanNetPPDataset_REGISTrain" if entry["dataset"] == "scpp" else "ScanNet200Dataset_REGISTrain"
    expected_regis = "ScanNetPPDataset_REGIS" if entry["dataset"] == "scpp" else "ScanNet200Dataset_REGIS"
    expected_split = pp_io.TRAIN_SPLIT if entry["dataset"] == "scpp" else "train"
    allowed_trainers = ("GFS_VL_Trainer", "GFS_VL_DualTeacherAccum_Trainer")
    try:
        declared_trainer = entry.get("trainer_type")
        _require(declared_trainer in allowed_trainers, "invalid declared trainer type")
        _require(cfg.train.type == declared_trainer, "trainer type differs from sealed ledger")
        _require(entry.get("training_type") == expected_train, "declared training dataset type mismatch")
        _require(cfg.data.train.type == expected_train, "not the REGISTrain training dataset")
        _require("dual_teacher_strict" not in cfg.data.train, "dual-teacher strict flag must be absent")
        for key in cfg.data.train.keys():
            lowered = str(key).lower()
            _require("anchor" not in lowered and "dual_teacher" not in lowered,
                     "dual-teacher anchor configuration present: " + str(key))
        _require(entry.get("teacher_control") == "no_extra_dualteacher_anchor",
                 "teacher control declaration mismatch")
        _require(entry.get("dual_teacher_strict") is False and entry.get("anchor_path") is None,
                 "ledger marks dual-teacher strict or anchor")
        _require(cfg.k_shot == shot and list(cfg.regis_train_list) == ["regis%d" % regis],
                 "config shot/regis mismatch")
        registration = cfg.data["regis%d" % regis]
        _require(registration.type == expected_regis and registration.seed == regis * 10
                 and registration.k_shot == shot and registration.split == expected_split,
                 "config registration mismatch")
        assertions = entry.get("teacher_assertions") or {}
        _require(isinstance(assertions, dict), "teacher assertions must be an object")
        for path, expected in assertions.items():
            _require(isinstance(path, str) and path
                     and isinstance(expected, (bool, int, float, str)),
                     "invalid teacher assertion")
            value = cfg
            for part in path.split("."):
                value = value[part]
            _require(value == expected, "teacher assertion mismatch: " + path)
    except (KeyError, AttributeError, TypeError) as exc:
        raise SourceIOError("incomplete training configuration") from exc
'''


IMPORT_GUARD_OLD = '''    for name, module in tuple(sys.modules.items()):
        if name != "pointcept" and not name.startswith("pointcept."):
            continue
        location = getattr(module, "__file__", None)
        _require(location is not None and _within(Path(location).resolve(), (root / "pointcept").resolve()),
                 "a different Pointcept checkout is already imported")
'''
IMPORT_GUARD_NEW = '''    reference = (root / "pointcept").resolve()
    for name, module in tuple(sys.modules.items()):
        if name != "pointcept" and not name.startswith("pointcept."):
            continue
        location = getattr(module, "__file__", None)
        if location is None:
            namespace_paths = getattr(module, "__path__", None)
            _require(namespace_paths is not None and len(tuple(namespace_paths)) > 0,
                     "imported Pointcept namespace has no path: " + name)
            for value in tuple(namespace_paths):
                _require(_within(Path(value).resolve(), reference),
                         "a different Pointcept checkout namespace is imported: " + name)
            continue
        _require(_within(Path(location).resolve(), reference),
                 "a different Pointcept checkout is already imported: " + name)
'''


def patch_common(text, remote_root, remote_repo):
    text = replace_assign(text, "ROOT", "ROOT = Path(%s)" % json.dumps(remote_root))
    text = replace_assign(text, "REPO", "REPO = Path(%s)" % json.dumps(remote_repo))
    return text


def patch_feature_io(text, inventory):
    lines = ["SOURCE_SHA256 = {"]
    for name in KEY_SOURCES:
        lines.append("    %s: %s," % (json.dumps(name), json.dumps(inventory[name]["sha256"])))
    lines.append("}")
    return replace_assign(text, "SOURCE_SHA256", "\n".join(lines))


def patch_source_io(text, feature_sha256):
    need(text.count(IMPORT_GUARD_OLD) == 1, "original Pointcept import guard not uniquely located")
    text = text.replace(IMPORT_GUARD_OLD, IMPORT_GUARD_NEW, 1)
    text = replace_assign(text, "_PP_SHA256", '_PP_SHA256 = "%s"' % feature_sha256)
    return replace_function(text, "_config_checks", NEW_CONFIG_CHECKS)


def build_code(bundle, remote_root, remote_repo, inventory):
    written, feature_sha = {}, None
    for relative in UNCHANGED_CODE + PATCHED_CODE:
        source = ORIGINAL_BUNDLE / "bundle_v1" / relative
        need(source.is_file(), "missing original code: " + relative)
        if relative in PINS:
            need(sha(source) == PINS[relative], "original pinned SHA differs: " + relative)
        if relative in UNCHANGED_CODE:
            # Byte-for-byte copy: never let text newline normalization alter a
            # source that another module pins by SHA.
            data = source.read_bytes()
            compile(data.decode("utf-8"), str(bundle / relative), "exec")
            write_new(bundle / relative, data)
            written[relative] = sha_bytes(data)
            continue
        # Patched files preserve every byte outside the exact replaced spans.
        text = source.read_bytes().decode("utf-8")
        if relative == "scannetpp_raw/common.py":
            text = patch_common(text, remote_root, remote_repo)
        elif relative == "scannetpp_raw/feature_io.py":
            text = patch_feature_io(text, inventory)
            feature_sha = sha_bytes(text.encode("utf-8"))
        elif relative == "scannetpp_raw/source_io.py":
            need(feature_sha is not None, "patched feature_io SHA is unavailable")
            text = patch_source_io(text, feature_sha)
        compile(text, str(bundle / relative), "exec")
        write_new(bundle / relative, text.encode("utf-8"))
        written[relative] = sha_bytes(text.encode("utf-8"))
    return written


def parse_config(data, key, entry, dataset_root):
    text = data.decode("utf-8")
    trainer = re.findall(r"(?m)^\s*train\s*=\s*dict\(type='([^']+)'\)\s*$", text)
    need(len(trainer) == 1, key + ": expected exactly one trainer declaration")
    trainer = trainer[0]
    need(trainer == entry["training_type"], key + ": trainer differs from baseline declaration")
    need(trainer in ALLOWED_TRAINERS, key + ": unregistered trainer type")
    train_types = re.findall(
        r"type='(ScanNet200Dataset_REGISTrain|ScanNetPPDataset_REGISTrain)'", text)
    need(train_types == [TRAIN_TYPES[entry["dataset"]]],
         key + ": expected exactly one REGISTrain training dataset")
    need(not FORBIDDEN_CONFIG.search(text), key + ": anchor/dual-teacher training field present")
    for token in ("type='RegisTrainSegmentor'", "type='PT-v3m1'",
                  "backbone_out_channels=256",
                  "k_shot = %d" % entry["shot"],
                  "regis_train_list = ['regis%d']" % entry["regis"],
                  "num_novel_classes=%d" % NOVEL_COUNTS[entry["dataset"]]):
        need(token in text, key + ": missing " + token)
    accum = re.findall(r"(?m)^\s*dual_teacher_accum_steps\s*=\s*(\d+)\s*$", text)
    return dict(trainer_type=trainer, training_type=train_types[0],
                dual_teacher_accum_steps=int(accum[0]) if accum else None,
                config_data_root=dataset_root,
                forbidden_terms_absent=True)


def _dict_keyword(node, name, context):
    need(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
         and node.func.id == "dict", context + " is not a dict(...) call")
    matches = [keyword.value for keyword in node.keywords if keyword.arg == name]
    need(len(matches) == 1, context + "." + name + " must occur exactly once")
    return matches[0]


def apply_config_override(key, data):
    """Return (controlled_bytes, exact_override_record_or_None).

    Only a single string literal at data.test.type may change.  The literal is
    required to occur exactly once in the whole file and exactly once through
    the AST path; all bytes outside its own line/column span must be identical.
    """
    spec = CONFIG_OVERRIDES.get(key)
    if spec is None:
        return data, None
    text = data.decode("utf-8")
    before, after = spec["before"], spec["after"]
    need(text.count(before) == 1,
         key + ": override literal must occur exactly once in the config")
    tree = ast.parse(text)
    assigns = [node for node in tree.body if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "data"
                       for target in node.targets)]
    need(len(assigns) == 1, key + ": expected exactly one data assignment")
    test_call = _dict_keyword(assigns[0].value, "test", key + ": data")
    type_node = _dict_keyword(test_call, "type", key + ": data.test")
    need(isinstance(type_node, ast.Constant) and type_node.value == before,
         key + ": data.test.type is not the declared original value")
    lines = text.splitlines(keepends=True)
    line = lines[type_node.lineno - 1]
    segment = line[type_node.col_offset:type_node.end_col_offset]
    need(ast.literal_eval(segment) == before, key + ": AST literal span mismatch")
    offset = sum(len(row) for row in lines[:type_node.lineno - 1]) + type_node.col_offset
    replaced = repr(after)
    controlled = text[:offset] + replaced + text[offset + len(segment):]
    need(controlled[:offset] == text[:offset]
         and controlled[offset + len(replaced):] == text[offset + len(segment):],
         key + ": bytes outside the single literal changed")
    compile(controlled, "<controlled:%s>" % key, "exec")
    record = {
        "key": key,
        "field": spec["field"],
        "before": before,
        "after": after,
        "before_sha256": sha_bytes(data),
        "after_sha256": sha_bytes(controlled.encode("utf-8")),
        "ast_node": "data.test.type",
        "ast_unique": True,
        "literal_occurrences": 1,
        "changed_span": [offset, offset + len(replaced)],
        "declared_alias_geometry_only": True,
        "note": "geometry-only parent pops type; TEST_vis is a visualization alias",
    }
    return controlled.encode("utf-8"), record


def validate_inputs(args):
    baseline = read_json_unique(args.baseline_sources)
    need(baseline.get("schema_version") == 1, "baseline sources schema")
    need(baseline.get("source") == "HOP3D_same_protocol_reproduction", "baseline source identity")
    entries = baseline.get("entries")
    need(isinstance(entries, dict) and len(entries) == 20, "baseline needs exactly 20 entries")
    inventory_raw = read_json_unique(args.source_inventory)
    need(inventory_raw.get("schema_version") == 1, "source inventory schema")
    root = inventory_raw.get("root") or inventory_raw.get("source_root")
    need(isinstance(root, str) and PurePosixPath(root).is_absolute(), "inventory root")
    files = inventory_raw.get("files")
    need(isinstance(files, dict) and len(files) >= args.min_source_files,
         "source inventory is too small")
    inventory = {}
    for relative, row in files.items():
        part = PurePosixPath(relative)
        need(isinstance(relative, str) and part.parts and part.parts[0] == "pointcept"
             and not part.is_absolute() and ".." not in part.parts and "\\" not in relative,
             "invalid inventory path: " + str(relative))
        need(isinstance(row, dict) and isinstance(row.get("sha256"), str)
             and HEX.fullmatch(row["sha256"]) and isinstance(row.get("bytes"), int)
             and row["bytes"] >= 0, "invalid inventory row: " + relative)
        inventory[relative] = {"sha256": row["sha256"], "bytes": row["bytes"]}
    for name in KEY_SOURCES:
        need(name in inventory, "inventory lacks key source: " + name)
    need(root == args.remote_repo, "inventory and declared source root differ")

    template = read_json_unique(args.template_ledger)
    need(template.get("schema_version") == 1 and isinstance(template.get("entries"), dict),
         "template ledger schema")
    need(set(template["entries"]) == set(entries), "template and baseline keys differ")
    return baseline, entries, inventory_raw, inventory, template


def validate_entry(key, entry, inventory, template_entry, args):
    dataset = entry.get("dataset")
    need(dataset in CLASS_COUNTS, key + ": dataset")
    match = re.fullmatch(r"(sc200|scpp)_k([15])_r([1-5])", key)
    need(match is not None and match.group(1) == dataset, key + ": key shape")
    shot, regis = int(match.group(2)), int(match.group(3))
    need(entry.get("shot") == shot and entry.get("regis") == regis, key + ": shot/regis")
    classes, base = CLASS_COUNTS[dataset]
    need(template_entry.get("dataset") == dataset and template_entry.get("shot") == shot
         and template_entry.get("regis") == regis
         and template_entry.get("num_classes") == classes
         and template_entry.get("num_base") == base, key + ": template identity")
    need(entry.get("training_type") in ALLOWED_TRAINERS, key + ": trainer declaration")
    need(entry.get("dual_teacher_strict") is False, key + ": dual_teacher_strict must be false")
    need(entry.get("anchor_path") is None, key + ": anchor_path must be null")
    need(entry.get("already_completed") is False, key + ": already_completed must be false")
    need(entry.get("source_training_identity") ==
         "HOP3D_REGISTrain_without_additional_dualteacher_anchor_dataset",
         key + ": source training identity")
    need(entry.get("historical_metric_identity_pass") is True, key + ": historical identity")
    need(isinstance(entry.get("historical_hm"), (int, float)), key + ": historical HM")
    for field in ("checkpoint_sha256", "config_sha256"):
        need(isinstance(entry.get(field), str) and HEX.fullmatch(entry[field]), key + ": " + field)
    for field in ("checkpoint_bytes", "config_bytes"):
        need(isinstance(entry.get(field), int) and entry[field] > 0, key + ": " + field)
    local = Path(entry["local_config_path"])
    need(local.is_file(), key + ": local config missing")
    data = local.read_bytes()
    need(len(data) == entry["config_bytes"] and sha_bytes(data) == entry["config_sha256"],
         key + ": local config bytes differ from declared identity")
    need(PurePosixPath(entry["checkpoint_path"]).is_absolute(), key + ": checkpoint path")
    need(PurePosixPath(entry["original_config_path"]).is_absolute(), key + ": config path")
    parsed = parse_config(data, key, entry, entry["original_config_path"])
    template_sources = template_entry.get("source_sha256")
    need(isinstance(template_sources, dict) and template_sources, key + ": template source SHAs")
    for name, digest in template_sources.items():
        need(name in inventory and inventory[name]["sha256"] == digest,
             key + ": inventory differs from sealed template for " + name)
    return dict(parsed=parsed, config_bytes=data, local_config_path=local)


def build(args):
    args.remote_root = str(PurePosixPath(args.remote_root))
    args.remote_repo = str(PurePosixPath(args.remote_repo))
    need(PurePosixPath(args.remote_root).is_absolute() and PurePosixPath(args.remote_repo).is_absolute(),
         "remote root/repo must be absolute POSIX paths")
    need(not args.remote_repo.startswith(args.remote_root + "/"),
         "source repo must be separate from experiment root")
    baseline, entries, inventory_raw, inventory, template = validate_inputs(args)
    data_map = dict(DEFAULT_PATHS)
    if args.data_root_map:
        extra = read_json_unique(args.data_root_map)
        need(isinstance(extra, dict), "data root map must be an object")
        data_map.update(extra)

    config_remote_dir = str(PurePosixPath(args.config_remote_dir)) if args.config_remote_dir else \
        str(PurePosixPath(args.remote_repo) / "source_hop3d_20261123_v3")
    need(PurePosixPath(config_remote_dir).is_absolute(), "config remote dir")
    need(config_remote_dir.startswith(args.remote_repo + "/"), "config copies must live under source root")

    checked = {}
    for key, entry in sorted(entries.items()):
        checked[key] = validate_entry(key, entry, inventory, template["entries"][key], args)

    if args.dry_run:
        print(json.dumps({
            "status": "dry_run_ok",
            "entries": len(checked),
            "remote_root": args.remote_root,
            "source_root": args.remote_repo,
            "config_remote_dir": config_remote_dir,
            "inventory_files": len(inventory),
            "trainers": {key: checked[key]["parsed"]["trainer_type"] for key in sorted(checked)},
            "blocked_keys": [key for key in sorted(entries) if entries[key].get("blocked_reason")],
        }, indent=2, ensure_ascii=False))
        return 0

    out = Path(args.out).resolve()
    need(out.is_absolute() and not out.exists() and not out.is_symlink(),
         "fresh output root required; existing target is never overwritten")
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / "bundle_v1"
    plans = out / "plans_v1"
    for directory in (bundle, plans, out / "runs", out / "logs", out / "reports"):
        directory.mkdir(parents=True, exist_ok=True)

    code = build_code(bundle, args.remote_root, args.remote_repo, inventory)

    config_files, config_original_files = {}, {}
    config_targets, config_overrides = [], []
    controlled_configs = {}
    for key in sorted(entries):
        original = checked[key]["config_bytes"]
        controlled, override = apply_config_override(key, original)
        controlled_configs[key] = (controlled, override)
        original_relative = "source_hop3d_configs_original/%s.py" % key
        write_new(bundle / original_relative, original)
        config_original_files[original_relative] = sha_bytes(original)
        relative = "source_hop3d_configs/%s.py" % key
        write_new(bundle / relative, controlled)
        config_files[relative] = sha_bytes(controlled)
        config_targets.append({
            "key": key,
            "source": str(bundle / relative),
            "relative": relative,
            "target": str(PurePosixPath(config_remote_dir) / (key + ".py")),
            "sha256": sha_bytes(controlled),
            "controlled": override is not None,
        })
        if override is not None:
            config_overrides.append(dict(override, relative=relative,
                                         original_relative=original_relative,
                                         target=str(PurePosixPath(config_remote_dir) / (key + ".py"))))

    ledger_entries = {}
    blocked = []
    for key in sorted(entries):
        source = template["entries"][key]
        entry = entries[key]
        parsed = checked[key]["parsed"]
        controlled, override = controlled_configs[key]
        controlled_sha = sha_bytes(controlled)
        sources = {name: inventory[name]["sha256"] for name in KEY_SOURCES}
        need(all(isinstance(value, str) and HEX.fullmatch(value) for value in sources.values()),
             key + ": source SHA values must be 64-character strings")
        mapped = dict(source)
        mapped.update({
            "already_completed": False,
            "anchor_path": None,
            "blocked_reason": entry.get("blocked_reason"),
            "checkpoint_bytes": entry["checkpoint_bytes"],
            "checkpoint_path": entry["checkpoint_path"],
            "checkpoint_sha256": entry["checkpoint_sha256"],
            "config_bytes": len(controlled),
            "config_origin": ("controlled_single_field_adapter" if override is not None
                              else "hop3d_original_bytes_preserved"),
            "config_override": override,
            "config_path": str(PurePosixPath(config_remote_dir) / (key + ".py")),
            "config_sha256": controlled_sha,
            "data_root": map_path(source["data_root"], data_map),
            "dual_teacher_accum_steps": parsed["dual_teacher_accum_steps"],
            "dual_teacher_strict": False,
            "historical_hm": entry["historical_hm"],
            "historical_identity_basis": entry["historical_identity_basis"],
            "historical_metric_identity_pass": True,
            "original_config_path": entry["original_config_path"],
            "original_config_sha256": entry["config_sha256"],
            "source_root": args.remote_repo,
            "source_sha256": sources,
            "source_training_identity": entry["source_training_identity"],
            "support_path": map_path(source["support_path"], data_map),
            "teacher_control": "no_extra_dualteacher_anchor",
            "teacher_assertions": entry.get("teacher_assertions") or {},
            "trainer_type": parsed["trainer_type"],
            "training_type": parsed["training_type"],
        })
        need(mapped["support_sha256"] == source["support_sha256"], key + ": support identity changed")
        need(mapped["query_inventory_sha256"] == source["query_inventory_sha256"],
             key + ": query inventory changed")
        need(mapped["query_scenes"] == source["query_scenes"]
             and mapped["query_geometry"] == source["query_geometry"], key + ": query geometry changed")
        if mapped["blocked_reason"]:
            blocked.append(key)
        ledger_entries[key] = mapped

    ledger = {
        "schema_version": 1,
        "source": baseline["source"],
        "source_root": args.remote_repo,
        "source_identity_evidence_sha256": baseline.get("source_identity_evidence_sha256"),
        "template_ledger_sha256": sha(Path(args.template_ledger)),
        "checkpoint_tensors_loaded": False,
        "query_gt_read": False,
        "teacher_control": "no_extra_dualteacher_anchor",
        "entries": ledger_entries,
    }
    write_json_new(plans / "source_ledger.json", ledger)
    ledger_sha = sha(plans / "source_ledger.json")

    write_json_new(plans / "source_inventory.json", inventory_raw)
    inventory_sha = sha(plans / "source_inventory.json")
    write_json_new(plans / "baseline_sources.json", baseline)
    baseline_sha = sha(plans / "baseline_sources.json")

    equivalence_sha = None
    if args.equivalence_evidence:
        evidence = read_json_unique(args.equivalence_evidence)
        need(evidence.get("schema_version") == 1, "equivalence evidence schema")
        need(evidence.get("runtime_source_is_recovery_repo") is True,
             "equivalence evidence must bind the recovery repo")
        write_json_new(plans / "source_equivalence.json", evidence)
        equivalence_sha = sha(plans / "source_equivalence.json")

    protocol = Path(args.protocol)
    need(protocol.is_file(), "base protocol file missing")
    supplement_path = Path(args.protocol_supplement)
    need(supplement_path.is_file(), "v2 protocol supplement missing")
    evidence_path = Path(args.visualization_evidence)
    need(evidence_path.is_file(), "visualization alias evidence missing")
    evidence = read_json_unique(evidence_path)
    need(evidence.get("query_gt_read") is False, "visualization evidence read query GT")
    need(any(row.get("sha256") ==
             "22e0866f25174b5c9fea75fcb62c97911ced16a4369c70d8956f1c5165387934"
             for row in evidence.get("files", [])),
         "visualization evidence does not bind the sealed scannet.py")
    protocol_base = protocol.read_bytes()
    protocol_supplement = supplement_path.read_bytes()
    header = ("\n\n---\n\n# v2 configuration adaptation appendix (normative)\n\n"
              "This file is the v1 fixed protocol followed by the v2 appendix. "
              "For the v2 experiment root, the appendix and the single-field "
              "test-type adaptation govern; the v1 root path in the base text is "
              "historical and is not the v2 formal root.\n\n").encode("utf-8")
    write_new(out / "protocol_v1.md", protocol_base + header + protocol_supplement)
    write_new(plans / "protocol_v2_supplement.md", protocol_supplement)
    write_new(plans / "visualization_alias_evidence.json", evidence_path.read_bytes())
    protocol_sha = sha(out / "protocol_v1.md")
    protocol_base_sha = sha_bytes(protocol_base)
    protocol_supplement_sha = sha_bytes(protocol_supplement)
    visualization_evidence_sha = sha(plans / "visualization_alias_evidence.json")

    tools_out = out / "tools_v1"
    tools_out.mkdir(parents=True, exist_ok=True)
    tools = {}
    for source in sorted(Path(args.tools_dir).glob("*.py")):
        data = source.read_bytes()
        write_new(tools_out / source.name, data)
        tools[source.name] = sha_bytes(data)
    for required in ("bootstrap_pointcept.py", "hop3d_readout_run.py",
                     "hop3d_readout_evaluate.py", "strict_load_check.py", "check_bundle.py"):
        need(required in tools, "required tool missing: " + required)

    data_roots = {
        dataset: {
            "config_value": "data/" + dataset,
            "link": str(PurePosixPath(args.remote_repo) / "data" / dataset),
            "expected": DEFAULT_PATHS["/datasets/public/" + dataset],
        }
        for dataset in ("ScanNet200", "ScanNetpp")
    }
    evaluation_semantics = {
        "runtime_source": "recovery_repo",
        "official_hop3d_byte_snapshot": False,
        "functional_equivalence_for_evaluation": True,
        "evidence": "20261123_hop3d_source_equivalence_v1.json",
        "model_default": {
            "recovery_sha256": inventory["pointcept/models/default.py"]["sha256"],
            "official_reference_sha256": "97b5196fe681fea5f777bd121382eab5ad49af40bb0325f72d7537d53e000774",
            "difference": "two unused imports only; RegisTrainSegmentor AST equal",
        },
        "transform": {
            "recovery_sha256": inventory["pointcept/datasets/transform.py"]["sha256"],
            "official_reference_sha256": "8a4795a5c724df4bab1b193cc468848d2906d31867e842ee2c2253d13aed59c4",
            "difference": "train-mode anchor auxiliary sampling only; test path identical",
        },
        "runtime_numeric_parity_check": "required in smoke stage; compare paired source HM",
    }
    if args.evaluation_semantics:
        extra = read_json_unique(args.evaluation_semantics)
        need(isinstance(extra, dict), "evaluation semantics must be an object")
        evaluation_semantics.update(extra)

    deploy = {
        "schema_version": 1,
        "remote_root": args.remote_root,
        "source_root": args.remote_repo,
        "bundle": {"local": "bundle_v1", "target": args.remote_root + "/bundle_v1"},
        "tools": {"local": "tools_v1", "target": args.remote_root + "/tools_v1"},
        "plans": {"local": "plans_v1", "target": args.remote_root + "/plans_v1"},
        "protocol": {"local": "protocol_v1.md", "target": args.remote_root + "/protocol_v1.md"},
        "protocol_appendix": {"local": "plans_v1/protocol_v2_supplement.md",
                              "target": args.remote_root + "/plans_v1/protocol_v2_supplement.md"},
        "visualization_alias_evidence": {
            "local": "plans_v1/visualization_alias_evidence.json",
            "target": args.remote_root + "/plans_v1/visualization_alias_evidence.json"},
        "source_configs": config_targets,
        "source_configs_original_in_bundle": "bundle_v1/source_hop3d_configs_original",
        "config_overrides": config_overrides,
        "repo_data_links": [
            {"link": row["link"], "target": row["expected"],
             "requirement": "must resolve to the mapped dataset root"}
            for row in data_roots.values()
        ],
        "create_dirs": ["runs", "logs", "reports"],
        "post_deploy_checks": [
            "sha256 of every deployed bundle/tools/plans file equals the local build",
            "repo/data/ScanNet200 and repo/data/ScanNetpp resolve to the mapped dataset roots",
            "source_hop3d_20261123_v3 configs are byte-identical to bundle_v1/source_hop3d_configs",
            "no output exists under <root>/runs before the first manually launched stage",
        ],
    }
    write_json_new(plans / "deploy_plan.json", deploy)
    deploy_sha = sha(plans / "deploy_plan.json")

    manifest = {
        "schema_version": 1,
        "kind": "hop3d_readout_transfer_v1",
        "root": args.remote_root,
        "source_root": args.remote_repo,
        "code": code,
        "tools": tools,
        "source_configs": config_files,
        "source_configs_original": config_original_files,
        "config_overrides": config_overrides,
        "keys": sorted(entries),
        "blocked_keys": blocked,
        "ledger_sha256": ledger_sha,
        "protocol_sha256": protocol_sha,
        "protocol_base_sha256": protocol_base_sha,
        "protocol_supplement_sha256": protocol_supplement_sha,
        "visualization_alias_evidence_sha256": visualization_evidence_sha,
        "protocol_composition": {
            "base": "v1 fixed protocol bytes",
            "supplement": "plans_v1/protocol_v2_supplement.md",
            "combined_file": "protocol_v1.md",
            "v1_root_in_base_text_is_historical": True,
            "v2_root": args.remote_root,
        },
        "source_inventory_sha256": inventory_sha,
        "baseline_sources_sha256": baseline_sha,
        "equivalence_evidence_sha256": equivalence_sha,
        "deploy_plan_sha256": deploy_sha,
        "source_identity_evidence_sha256": baseline.get("source_identity_evidence_sha256"),
        "data_root_resolution": {
            "policy": "original config bytes preserved; data_root resolves relative to source_root",
            "source_root": args.remote_repo,
            "dataset_roots": data_roots,
        },
        "evaluation_semantics": evaluation_semantics,
        "declarations": {
            "source": baseline["source"],
            "official_hop3d_byte_snapshot": False,
            "functional_equivalence_for_evaluation": True,
            "dual_teacher_checkpoint_reuse": False,
            "teacher_control": "no_extra_dualteacher_anchor",
            "hop3d_native_vlm_terms_preserved": True,
            "checkpoint_mapping_verified": True,
            "regression_weights_used": False,
            "single_field_config_adaptation": True,
            "config_adaptation_key": "sc200_k5_r1",
            "test_vis_alias_geometry_only": True,
            "original_config_bytes_retained": True,
            "other_nineteen_configs_original": True,
        },
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    write_json_new(plans / "manifest.json", manifest)
    manifest_sha = sha(plans / "manifest.json")
    write_new(plans / "manifest.sha256", (manifest_sha + "\n").encode("ascii"))

    report = {
        "status": "built_not_deployed",
        "out": str(out),
        "remote_root": args.remote_root,
        "source_root": args.remote_repo,
        "manifest_sha256": manifest_sha,
        "ledger_sha256": ledger_sha,
        "source_inventory_sha256": inventory_sha,
        "protocol_sha256": protocol_sha,
        "protocol_base_sha256": protocol_base_sha,
        "protocol_supplement_sha256": protocol_supplement_sha,
        "visualization_alias_evidence_sha256": visualization_evidence_sha,
        "baseline_sources_sha256": baseline_sha,
        "equivalence_evidence_sha256": equivalence_sha,
        "entries": len(entries),
        "blocked_keys": blocked,
        "code_files": sorted(code),
        "tool_files": sorted(tools),
        "config_files": len(config_files),
        "config_overrides": config_overrides,
        "code_diffs": {
            "scannetpp_raw/common.py": "ROOT and REPO constants only",
            "scannetpp_raw/source_io.py": "_config_checks replaced with exact HOP3D REGISTrain/trainer/anchor assertions",
            "scannetpp_raw/feature_io.py": "SOURCE_SHA256 expanded from 4 to 9 sealed recovery-repo sources",
            "config_adapter": "sc200_k5_r1 controlled copy only: data.test.type TEST_vis->TEST, AST-verified single literal",
            "unchanged": list(UNCHANGED_CODE),
        },
        "data_root_policy": "original HOP3D configs byte-identical in source_configs_original; controlled copies differ only for sc200_k5_r1",
        "teacher_control": "no_extra_dualteacher_anchor",
        "usage": {
            "strict_load": "python tools/strict_load_check.py --manifest <root>/plans_v1/manifest.json --out <root>/reports/strict_load_v1.json",
            "smoke": "python tools/hop3d_readout_run.py --key <key> --stage smoke --gpu 7 --seed 20261106 --out-dir <root>/runs/<key>_smoke_s20261106_a1",
            "support": "python tools/hop3d_readout_run.py --key <key> --stage support --gpu 7 --seed 20261106 --out-dir <root>/runs/<key>_support_s20261106_a1",
            "select": "python tools/hop3d_readout_run.py --key <key> --stage select --seed 20261106 --out-dir <root>/runs/<key>_select_s20261106_a1 --input-dir <support_dir> --input-seal-sha256 <support_seal>",
            "query": "python tools/hop3d_readout_run.py --key <key> --stage query --gpu 7 --seed <20261106|20261107> --out-dir <root>/runs/<key>_query_s<seed>_a1 --input-dir <select_dir> --input-seal-sha256 <select_seal>",
            "evaluate": "python tools/hop3d_readout_evaluate.py --key <key> --out-dir <root>/runs/<key>_evaluate_a1 --prediction-dir-a <query06_dir> --prediction-seal-a <seal06> --prediction-dir-b <query07_dir> --prediction-seal-b <seal07>",
            "self_check": "python tools/check_bundle.py --root <built_tree>",
        },
    }
    write_json_new(out / "reports" / "build_report.json", report)
    print(json.dumps({"status": "built", "out": str(out), "manifest_sha256": manifest_sha,
                      "entries": len(entries), "blocked_keys": blocked}, ensure_ascii=False))
    return 0


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-sources", required=True)
    p.add_argument("--source-inventory", required=True)
    p.add_argument("--template-ledger", required=True)
    p.add_argument("--protocol", required=True)
    p.add_argument("--protocol-supplement", default=str(DEFAULT_SUPPLEMENT))
    p.add_argument("--visualization-evidence", default=str(DEFAULT_VISUALIZATION_EVIDENCE))
    p.add_argument("--remote-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--remote-repo", default="/chencen005/users/duqifei/work2_recovery_20261118_v1/repo")
    p.add_argument("--config-remote-dir", default="")
    p.add_argument("--tools-dir", default=str(HERE.parent / "tools"))
    p.add_argument("--data-root-map", default="")
    p.add_argument("--evaluation-semantics", default="")
    p.add_argument("--equivalence-evidence", default=str(DEFAULT_EQUIVALENCE))
    p.add_argument("--min-source-files", type=int, default=150)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return build(args)
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
