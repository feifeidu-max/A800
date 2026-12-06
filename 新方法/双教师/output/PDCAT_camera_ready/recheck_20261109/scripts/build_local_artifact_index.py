#!/usr/bin/env python3
"""Build a local inventory manifest and a measurement summary for the partial
PDCAT audit artifact package. Read-only over the package; writes only
manifest.json and measurements.json next to it. Run with: python -I this_file.
"""
import hashlib
import json
import os
import sys

ROOT = r"C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109/repro_artifacts_partial"
OUT_MANIFEST = os.path.join(ROOT, "manifest.json")
OUT_MEASURE = os.path.join(ROOT, "measurements.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def walk():
    files = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames.sort()
        for name in sorted(filenames):
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, ROOT).replace("\\", "/")
            if rel in ("manifest.json", "measurements.json"):
                continue
            files.append({"path": rel, "bytes": os.path.getsize(p), "sha256": sha256(p)})
    return files


def support_counts():
    out = {}
    d = os.path.join(ROOT, "support_lists")
    for name in sorted(os.listdir(d)):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(d, name), "r", encoding="utf-8", errors="replace") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        rels = [ln.split("\t")[-1].strip() for ln in lines]
        out[name] = {"lines": len(lines), "unique_paths": len(set(rels)),
                     "duplicates": len(rels) - len(set(rels))}
    return out


def bank_manifest_summary():
    out = {}
    base = os.path.join(ROOT, "banks_manifest")
    for reg in sorted(os.listdir(base)):
        p = os.path.join(base, reg, "manifest.json")
        if not os.path.isfile(p):
            continue
        d = json.load(open(p))
        out[reg] = {
            "bytes": os.path.getsize(p),
            "schema": d.get("schema"),
            "n_scenes": d.get("n_scenes"),
            "anchor_points": d.get("anchor_points"),
            "total_points": d.get("total_points"),
            "anchor_coverage": d.get("anchor_coverage"),
            "scene_set_sha256": d.get("scene_set_sha256"),
            "calibration_sha256": d.get("calibration_sha256"),
            "label_provenance": d.get("label_provenance"),
        }
    return out


def main():
    files = walk()
    measurements = {
        "schema": "pdcat_annotation_cost_audit_local_v1",
        "audit_date": "2026-11-09",
        "package_status": "partial",
        "server_bank_bytes_du_sb": {
            "f2_anchor_isb_regis1_v2c": 873725126,
            "f2_anchor_isb_regis2_v2c": 873725125,
            "f2_anchor_isb_regis3_v2c": 873725176,
            "f2_anchor_isb_regis4_v2c": 873725146,
            "f2_anchor_isb_regis5_v2c": 873725126,
        },
        "server_bank_bytes_total": 4368625699,
        "server_bank_entries_per_dir": 1202,
        "server_bank_scene_npz_per_dir": 1201,
        "support_lists": support_counts(),
        "bank_manifests": bank_manifest_summary(),
        "checkpoint_paths_from_cfg": {
            "phase1_student": "./exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth",
            "regionplc_3d_vlm_weight": "./pretrain_weights/sparseunet32_636.pth",
            "regionplc_3d_vlm_weight_bytes": 120892450,
        },
        "not_copied_scripts": [
            "hop3d_extensions.py",
            "gfs_class_space_v4.py",
            "gfs_class_space_pp.py",
        ],
        "not_included": [
            "teacher weights (sparseunet32_636.pth, model_best.pth)",
            "dataset caches / scene npz",
            "credentials",
        ],
        "unknown_or_unverified": [
            "Open3DIS checkpoint path and model config",
            "CLIP text tower identity / projection parameter file",
            "teacher inference wall time and GPU/hardware log",
            "86.7M valid-point definition (only 146,710,897 Open3DIS audit count located)",
            "~30 s bank build time (no timing log)",
            "which single scene is missing from the 1,200-scene audit (bank/manifest has 1,201)",
        ],
    }
    payload = {
        "schema": "pdcat_audit_artifact_inventory_v1",
        "root": ROOT.replace("\\", "/"),
        "created": "2026-11-09",
        "note": "Partial package copied read-only from the A800 server for the PDCAT annotation/cost audit. Do not execute; inspect only.",
        "n_files": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
        "files": files,
    }
    with open(OUT_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    with open(OUT_MEASURE, "w", encoding="utf-8") as f:
        json.dump(measurements, f, indent=1)
    print("wrote", OUT_MANIFEST, len(files), "files")
    print("wrote", OUT_MEASURE)


if __name__ == "__main__":
    sys.exit(main())
