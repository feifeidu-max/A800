#!/usr/bin/env python3
"""Local helper: build transfer/extraction manifest for the 14 original sc200 5-shot archives.

Read-only w.r.t. the original experiment records. Writes only the manifest JSON under
工作二_TTA/恢复/tools/ (new file). Verifies local archive bytes/hashes against the
already-verified a2 report and verifies the original score-calibration selection seal
binding for registration 1.

Usage:
  python -I -B 20261118_restore_sc200_helper.py [--check-local] [--out PATH]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys

DEFAULT_REPORT = r"C:\Ai\a800\新方法\双教师\工作二_TTA\恢复\20261118_sc200_archive_verified_a2.json"
DEFAULT_OUT = r"C:\Ai\a800\新方法\双教师\工作二_TTA\恢复\tools\20261118_sc200_restore_manifest.json"

CAL_SELECTION_DIR = r"C:\Ai\a800\新方法\双教师\工作二_TTA\实验记录\20261108_score_calibration\select_attempt1"
CAL_SELECTION_FILES = ("selection.json", "selection_seal.json")
CAL_SELECTION_SEAL_SHA = "0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da"


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def slug_for(reg: int, seed, kind: str) -> str:
    if kind == "full_prediction":
        return f"reg{reg}_seed{seed}_full_pred"
    return f"reg{reg}_support_full"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=DEFAULT_REPORT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--check-local", action="store_true", help="recompute local archive sha256")
    args = ap.parse_args()

    report = json.load(open(args.report, encoding="utf-8"))
    assert report["schema_version"] == 1
    results = report["results"]
    assert len(results) == 14, len(results)
    assert report["total_archives"] == 14

    entries = []
    problems = []
    seen_slugs = set()
    for idx, x in enumerate(results):
        slug = slug_for(x["registration"], x["seed"], x["kind"])
        if slug in seen_slugs:
            problems.append(f"duplicate slug {slug}")
        seen_slugs.add(slug)
        apath = x["path"]
        spath = x["seal_path"]
        if not os.path.isfile(apath):
            problems.append(f"missing archive {apath}")
            continue
        if not os.path.isfile(spath):
            problems.append(f"missing seal {spath}")
            continue
        abytes = os.path.getsize(apath)
        sbytes = os.path.getsize(spath)
        asha = sha256_file(apath) if args.check_local else None
        if args.check_local:
            if abytes != x["archive_bytes"]:
                problems.append(f"{slug}: archive bytes {abytes} != report {x['archive_bytes']}")
            if asha != x["archive_sha256"]:
                problems.append(f"{slug}: archive sha {asha} != report {x['archive_sha256']}")
        seal = json.load(open(spath, encoding="utf-8"))
        seal_files = seal["files"]
        base_names = [os.path.basename(k) for k in seal_files]
        if len(base_names) != len(set(base_names)):
            problems.append(f"{slug}: duplicate basenames in seal")
        expected_files = int(x["files"])
        seal_count = len(seal_files)
        if seal_count != int(x["seal_members_expected"]):
            problems.append(f"{slug}: seal count {seal_count} != report {x['seal_members_expected']}")
        if seal_count != int(x["seal_members_verified"]):
            problems.append(f"{slug}: report seal verified count differs from expected")
        if x["missing_from_archive"] or x["mismatched_members"]:
            problems.append(f"{slug}: report already lists missing/mismatched members")
        if expected_files < seal_count:
            problems.append(f"{slug}: file count < seal count")
        seal_name = os.path.basename(spath)
        entries.append(
            {
                "index": idx,
                "slug": slug,
                "registration": x["registration"],
                "seed": x["seed"],
                "kind": x["kind"],
                "archive_local": apath,
                "archive_rel": f"archives/{slug}/bundle.tar.gz",
                "archive_bytes": abytes,
                "archive_bytes_report": int(x["archive_bytes"]),
                "archive_sha256_local": asha,
                "archive_sha256_report": x["archive_sha256"],
                "seal_local": spath,
                "seal_name": seal_name,
                "seal_rel": f"archives/{slug}/seal/{seal_name}",
                "seal_bytes": sbytes,
                "seal_sha256_local": sha256_file(spath),
                "extract_rel": f"archives/{slug}/extracted",
                "expected_regular_files": expected_files,
                "expected_dir_members": 1,
                "seal_member_count": seal_count,
                "expected_unsealed_count": expected_files - seal_count,
                "member_counts": x["member_counts"],
                "scene_predictions": len(seal.get("scene_predictions", [])),
                "report_status": x["status"],
            }
        )

    # Original score-calibration selection (registration 1 source binding).
    selections = []
    sel_seal_path = os.path.join(CAL_SELECTION_DIR, "selection_seal.json")
    if os.path.isfile(sel_seal_path):
        shasha = sha256_file(sel_seal_path)
        if shasha != CAL_SELECTION_SEAL_SHA:
            problems.append(f"selection_seal sha {shasha} != expected {CAL_SELECTION_SEAL_SHA}")
        for name in CAL_SELECTION_FILES:
            p = os.path.join(CAL_SELECTION_DIR, name)
            if not os.path.isfile(p):
                problems.append(f"missing calibration selection file {p}")
                continue
            selections.append(
                {
                    "role": "sc200_reg1_source_calibration_selection",
                    "local": p,
                    "rel": f"selections/20261108_score_calibration_select_attempt1/{name}",
                    "bytes": os.path.getsize(p),
                    "sha256": sha256_file(p),
                }
            )
        # Confirm the reg1 full seals actually bind this exact selection seal hash.
        for e in entries:
            if e["registration"] == 1 and e["kind"] == "full_prediction":
                seal = json.load(open(e["seal_local"], encoding="utf-8"))
                bound = seal.get("inputs", {}).get("source_calibration_selection")
                if bound != CAL_SELECTION_SEAL_SHA:
                    problems.append(f"{e['slug']}: source_calibration_selection {bound} != {CAL_SELECTION_SEAL_SHA}")
    else:
        problems.append("original score_calibration selection_seal.json not found (not substituting feature_preprocess)")

    manifest = {
        "schema_version": 1,
        "created_local": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_report": args.report,
        "source_report_sha256": sha256_file(args.report),
        "total_archives": len(entries),
        "total_archive_bytes": sum(e["archive_bytes"] for e in entries),
        "archives": entries,
        "selections": selections,
        "selection_seal_sha256_bound": CAL_SELECTION_SEAL_SHA,
        "problems": problems,
        "local_status": "ok" if not problems else "problems",
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        # never overwrite silently
        raise SystemExit(f"refusing to overwrite existing manifest: {args.out}")
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
        f.write("\n")

    print(json.dumps(
        {
            "out": args.out,
            "total_archives": len(entries),
            "total_bytes": manifest["total_archive_bytes"],
            "selections": [(s["rel"], s["bytes"], s["sha256"]) for s in selections],
            "problems": problems,
        },
        ensure_ascii=False, indent=1))
    return 0 if not problems else 2


if __name__ == "__main__":
    sys.exit(main())
