"""Context construction for the second-work anchor-readout experiments.

Chains read-only to the sealed 2026-11-09 source ledger, restricts the query
inventory to the frozen development/confirmation scenes, and requires a fresh
output directory. Query labels are never referenced here.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109")
BUNDLE = UPSTREAM / "bundle_v1"
HEX = re.compile(r"[0-9a-f]{64}")
SEEDS = (20261106, 20261107)
STAGES = ("support", "dump", "anchors", "fit", "predict", "evaluate")


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value, replace=False):
    path = Path(path)
    if path.exists() and not replace:
        raise ValueError("refusing to overwrite: " + str(path))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False),
                   encoding="utf-8")
    tmp.replace(path)


def bind(path, expected):
    path = Path(path)
    need(isinstance(expected, str) and HEX.fullmatch(expected) and path.is_file()
         and not path.is_symlink() and sha(path) == expected, "SHA mismatch: " + str(path))


def load_manifest(args):
    path = Path(args.manifest).resolve()
    need(path == ROOT / "plans_v1" / "manifest.json", "fixed manifest required")
    bind(path, args.manifest_sha256)
    manifest = read_json(path)
    need(manifest.get("schema_version") == 1 and str(ROOT) == manifest["root"], "manifest identity")
    for relative, digest in manifest["code"].items():
        bind(ROOT / relative, digest)
    bind(UPSTREAM / "plans_v1" / "manifest.json", manifest["upstream_manifest_sha256"])
    upstream = read_json(UPSTREAM / "plans_v1" / "manifest.json")
    bind(UPSTREAM / "plans_v1" / "source_ledger.json", upstream["ledger_sha256"])
    bind(ROOT / "plans_v1" / "dev_scene_lists.json", manifest["dev_scene_lists_sha256"])
    return manifest, upstream


def verify_geometry(entry, scene):
    for name in ("coord", "color", "normal"):
        path = Path(entry["data_root"]) / "val" / scene / (name + ".npy")
        row = entry["query_geometry"][scene][name]
        need(path.is_file() and path.stat().st_size == row["bytes"] and sha(path) == row["sha256"],
             "query geometry mismatch: %s/%s" % (scene, name))


def build(args, allow_existing=False):
    manifest, upstream = load_manifest(args)
    ledger = read_json(UPSTREAM / "plans_v1" / "source_ledger.json")
    need(ledger.get("query_gt_read") is False, "upstream ledger claims GT was read")
    key = args.key
    need(re.fullmatch(r"(sc200|scpp)_k[15]_r[1-5]", key) and key in ledger["entries"], "invalid source key")
    entry = dict(ledger["entries"][key])
    registered_config_sha256 = entry["config_sha256"]
    overrides_path = ROOT / "plans_v1" / "source_overrides.json"
    if overrides_path.exists():
        bind(overrides_path, manifest["source_overrides_sha256"])
        overrides = read_json(overrides_path)
        need(overrides.get("schema_version") == 1, "override schema")
        if key in overrides.get("entries", {}):
            declared = overrides["entries"][key]
            need(declared.get("reason"), "override must state a reason")
            for field in declared["set"]:
                need(field in ("config_path", "config_sha256"), "unsupported override field")
                entry[field] = declared["set"][field]
            entry["override"] = dict(reason=declared["reason"], derived_from=declared.get("derived_from"))
    need(key == "%s_k%d_r%d" % (entry["dataset"], entry["shot"], entry["regis"]), "key/entry mismatch")
    need(entry["num_base"] == 12 and entry["num_classes"] == (57 if entry["dataset"] == "sc200" else 30),
         "taxonomy mismatch")
    for name in ("config", "checkpoint", "support"):
        bind(Path(entry[name + "_path"]), entry[name + "_sha256"])
    bind(Path(entry["original_config_path"]), registered_config_sha256)

    lists = read_json(ROOT / "plans_v1" / "dev_scene_lists.json")
    scope = args.scope
    need(scope in ("d12", "c24", "full", "support"), "invalid scope")
    if scope == "support":
        scenes = list(entry["query_scenes"])  # geometry only used for parent exclusion
    elif scope == "full":
        scenes = list(entry["query_scenes"])
    else:
        scenes = list(lists["datasets"][entry["dataset"]][scope])
    need(scenes and len(set(scenes)) == len(scenes), "invalid scene scope")
    need(set(scenes) <= set(entry["query_scenes"]), "scene outside registered inventory")

    stage = args.stage
    need(stage in STAGES, "invalid stage")
    gpu = None if args.gpu in (None, "none") else int(args.gpu)
    need(gpu == 7 or (gpu is None and stage in ("fit", "predict", "evaluate")), "only GPU7 may be used")
    seed = args.seed
    need(seed in SEEDS, "invalid stage RNG")

    out = Path(args.out_dir)
    need(out.is_absolute() and out.parent == ROOT / "runs" and out.name.startswith(key + "_"), "invalid output")
    if not allow_existing:
        need(not out.exists() and not out.is_symlink(), "fresh output required")
        out.mkdir(parents=True, exist_ok=False)
    else:
        need(out.is_dir() and not out.is_symlink(), "existing sealed output required")

    ctx = dict(entry=entry, key=key, root=ROOT, out=out, stage=stage, seed=seed,
               physical_gpu=gpu, scope=scope, scenes=scenes,
               manifest_sha256=args.manifest_sha256, ledger_sha256=upstream["ledger_sha256"],
               dev_scene_lists_sha256=manifest["dev_scene_lists_sha256"],
               upstream_manifest_sha256=manifest["upstream_manifest_sha256"])
    if args.verify_geometry:
        for scene in scenes:
            verify_geometry(entry, scene)
    return ctx


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--scope", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=SEEDS[0])
    p.add_argument("--gpu", default="none")
    p.add_argument("--verify-geometry", action="store_true")
    return p
