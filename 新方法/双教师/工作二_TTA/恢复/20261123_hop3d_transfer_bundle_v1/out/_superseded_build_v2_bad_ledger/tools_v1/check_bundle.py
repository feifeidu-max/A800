#!/usr/bin/env python3
"""Offline structural check of a built HOP3D-readout bundle (no data/GPU)."""
import argparse
import json
import sys
from pathlib import Path, PurePosixPath


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def check(root):
    root = Path(root).resolve()
    bundle, plans = root / "bundle_v1", root / "plans_v1"
    manifest_path = plans / "manifest.json"
    anchor = plans / "manifest.sha256"
    need(manifest_path.is_file() and anchor.is_file(), "manifest/anchor missing")
    expected = anchor.read_text(encoding="ascii").strip()
    need(len(expected) == 64 and sha(manifest_path) == expected, "manifest SHA anchor")
    manifest = read_json(manifest_path)
    need(manifest.get("kind") == "hop3d_readout_transfer_v1"
         and PurePosixPath(manifest.get("root", "")).is_absolute(), "manifest identity")
    need(manifest.get("declarations", {}).get("official_hop3d_byte_snapshot") is False,
         "official snapshot declaration must be false")
    need(manifest.get("declarations", {}).get("dual_teacher_checkpoint_reuse") is False,
         "dual-teacher checkpoint reuse must be false")
    for relative, digest in manifest["code"].items():
        need(sha(bundle / relative) == digest, "code SHA: " + relative)
    for name, digest in manifest["tools"].items():
        need(sha(root / "tools_v1" / name) == digest, "tool SHA: " + name)
    for relative, digest in manifest["source_configs"].items():
        need(sha(bundle / relative) == digest, "config SHA: " + relative)
    need(sha(plans / "source_inventory.json") == manifest["source_inventory_sha256"],
         "inventory SHA")
    need(sha(plans / "source_ledger.json") == manifest["ledger_sha256"], "ledger SHA")
    need(sha(plans / "baseline_sources.json") == manifest["baseline_sources_sha256"],
         "baseline SHA")
    need(sha(root / "protocol_v1.md") == manifest["protocol_sha256"], "protocol SHA")
    need(sha(plans / "deploy_plan.json") == manifest["deploy_plan_sha256"], "deploy plan SHA")
    inventory = read_json(plans / "source_inventory.json")
    need(inventory.get("root") == manifest["source_root"], "inventory root")
    ledger = read_json(plans / "source_ledger.json")
    need(ledger.get("source_root") == manifest["source_root"], "ledger source root")
    need(ledger.get("teacher_control") == "no_extra_dualteacher_anchor", "teacher control")
    need(ledger.get("checkpoint_tensors_loaded") is False
         and ledger.get("query_gt_read") is False, "ledger boundary flags")
    entries = ledger["entries"]
    need(set(entries) == set(manifest["keys"]) and len(entries) == 20, "ledger key inventory")
    for key, entry in entries.items():
        need(entry["dataset"] in ("sc200", "scpp"), key + ": dataset")
        need(key == "%s_k%d_r%d" % (entry["dataset"], entry["shot"], entry["regis"]),
             key + ": key shape")
        need(entry["training_type"] == ("ScanNet200Dataset_REGISTrain" if entry["dataset"] == "sc200"
                                        else "ScanNetPPDataset_REGISTrain"), key + ": REGISTrain")
        need(entry["trainer_type"] in ("GFS_VL_Trainer", "GFS_VL_DualTeacherAccum_Trainer"),
             key + ": trainer")
        need(entry["teacher_control"] == "no_extra_dualteacher_anchor", key + ": teacher control")
        need(entry["dual_teacher_strict"] is False and entry["anchor_path"] is None,
             key + ": strict/anchor")
        need(entry["already_completed"] is False, key + ": completed")
        need(entry["historical_metric_identity_pass"] is True, key + ": historical identity")
        config_posix = PurePosixPath(entry["config_path"])
        source_posix = PurePosixPath(manifest["source_root"])
        need(config_posix == source_posix or source_posix in config_posix.parents,
             key + ": config path")
        need(entry["config_sha256"] == sha(bundle / "source_hop3d_configs" / (key + ".py")),
             key + ": config bytes")
        need(sorted(entry["source_sha256"]) == sorted([
            "pointcept/datasets/defaults.py", "pointcept/datasets/transform.py",
            "pointcept/datasets/utils.py", "pointcept/models/default.py",
            "pointcept/engines/test.py", "pointcept/datasets/scannet.py",
            "pointcept/datasets/scannetpp.py",
            "pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py",
            "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py",
        ]), key + ": nine-source ledger")
        for name, digest in entry["source_sha256"].items():
            need(inventory["files"].get(name, {}).get("sha256") == digest,
                 key + ": inventory/source mismatch: " + name)
        need(entry["support_sha256"] and entry["query_inventory_sha256"], key + ": support/geometry")
    for name in ("runs", "logs", "reports"):
        need((root / name).is_dir(), "missing directory: " + name)
    existing = [str(path) for path in (root / "runs").rglob("*") if path.is_file()]
    need(not existing, "runs must be empty before the first manually launched stage")
    return {"status": "ok", "root": str(root), "manifest_sha256": expected,
            "entries": len(entries), "inventory_files": len(inventory["files"]),
            "blocked_keys": [key for key, entry in entries.items() if entry.get("blocked_reason")]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(check(args.root), ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
