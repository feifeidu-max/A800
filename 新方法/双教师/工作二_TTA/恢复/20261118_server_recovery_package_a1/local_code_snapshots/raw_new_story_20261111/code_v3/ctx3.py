"""Context builder for the decision-repair stage 2 (perturbation-stability gate).

Separate root artifacts from stage 1: new code directory, new manifest, new spec.
Stage-1 fit output is consumed read-only as a declared, SHA-bound dependency.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
              "work2_raw_four_settings_20261109/plans_v1/source_ledger.json")
SEEDS = (20261106, 20261107)
HEX = re.compile(r"[0-9a-f]{64}\Z")
STAGES = ("fit", "predict", "evaluate")
SPEC = "spec_stage2.json"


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
    def unique(pairs):
        out = {}
        for key, value in pairs:
            need(key not in out, "duplicate JSON key: " + key)
            out[key] = value
        return out
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def write_json(path, value, replace=False):
    path = Path(path)
    if path.exists() and not replace:
        raise ValueError("refusing to overwrite: " + str(path))
    temporary = path.with_name(path.name + ".tmp-" + str(os.getpid())) if replace else path
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(str(temporary), str(path))


def bind(path, expected):
    path = Path(path)
    need(isinstance(expected, str) and HEX.fullmatch(expected) and path.is_file()
         and not path.is_symlink() and sha(path) == expected, "SHA mismatch: " + str(path))


def load_manifest(args):
    path = Path(args.manifest).resolve()
    need(path == ROOT / "plans_v3" / "manifest.json", "fixed stage-2 manifest required")
    bind(path, args.manifest_sha256)
    manifest = read_json(path)
    need(manifest.get("schema_version") == 1 and Path(manifest["root"]).resolve() == ROOT,
         "manifest identity")
    for relative, digest in manifest["code"].items():
        bind(ROOT / relative, digest)
    bind(LEDGER, manifest["ledger_sha256"])
    bind(ROOT / "plans_v3" / "dev_scene_lists.json", manifest["dev_scene_lists_sha256"])
    bind(ROOT / "plans_v3" / SPEC, manifest["spec_sha256"])
    return manifest


def build(args, allow_existing=False):
    manifest = load_manifest(args)
    ledger = read_json(LEDGER)
    need(ledger.get("query_gt_read") is False, "upstream ledger claims GT was read")
    key = args.key
    need(re.fullmatch(r"(sc200|scpp)_k[15]_r[1-5]", key) and key in ledger["entries"],
         "invalid source key")
    entry = ledger["entries"][key]
    need(entry["num_base"] == 12 and entry["num_classes"] == (57 if entry["dataset"] == "sc200" else 30),
         "taxonomy mismatch")
    need(key == "%s_k%d_r%d" % (entry["dataset"], entry["shot"], entry["regis"]), "key/entry mismatch")

    lists = read_json(ROOT / "plans_v3" / "dev_scene_lists.json")
    scope = args.scope
    need(scope in ("d12", "c24"), "stage 2 uses the frozen development/confirmation scopes only")
    scenes = list(lists["datasets"][entry["dataset"]][scope])
    need(scenes and len(set(scenes)) == len(scenes), "invalid scene scope")
    need(set(scenes) <= set(entry["query_scenes"]), "scene outside registered inventory")

    stage = args.stage
    need(stage in STAGES, "invalid stage")
    seed = args.seed
    need(seed in SEEDS, "invalid stage RNG")

    out = Path(args.out_dir)
    need(out.is_absolute() and out.parent == ROOT / "runs" and out.name.startswith(key + "_"),
         "invalid output")
    if not allow_existing:
        need(not out.exists() and not out.is_symlink(), "fresh output required")
        out.mkdir(parents=True, exist_ok=False)
    else:
        need(out.is_dir() and not out.is_symlink(), "existing sealed output required")
    return dict(entry=entry, key=key, root=ROOT, out=out, stage=stage, seed=seed, scope=scope,
                scenes=scenes, manifest_sha256=args.manifest_sha256,
                ledger_sha256=manifest["ledger_sha256"], spec_sha256=manifest["spec_sha256"],
                dev_scene_lists_sha256=manifest["dev_scene_lists_sha256"])


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--scope", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=SEEDS[0])
    return p
