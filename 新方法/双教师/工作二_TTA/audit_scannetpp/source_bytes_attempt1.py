#!/usr/bin/env python3
"""Read-only source/checkpoint byte verification for the ScanNet++ raw experiment.

Streams each of the ten per-registration checkpoints exactly once over SSH,
compares config / original config / support TXT / seven pinned Pointcept sources
against the frozen source ledger, and re-checks the deployed bundle against its
manifest.  CPU only on both sides: no torch, no GPU, no torch.load, no writes on
the remote host.  The captured result of the 2026-11-09 run is stored next to
this file's sibling evidence directory as source_bytes_attempt1.json.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OUT = WORK / "实验记录/20261109_scannetpp_audit/source_bytes_attempt1.json"
ROOT = "/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109"
REPO = "/duqifei/duqifei/fewshot/HOP3D"

REMOTE = r'''
import hashlib, json, os, subprocess, time
from pathlib import Path

ROOT = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109")
REPO = Path("/duqifei/duqifei/fewshot/HOP3D")
LEDGER = ROOT / "plans_v1/source_ledger.json"
MANIFEST = ROOT / "plans_v1/manifest.json"
LEDGER_SHA = "bae05dafa62dbb7d277896c86f48583182da48274c7a620de64904a7c039d471"
MANIFEST_SHA = "c335bf8b8dec8e12a13c5d556add7758ef39b510a7251e5e94bb70776a95ec14"
SOURCES = (
    "pointcept/datasets/defaults.py",
    "pointcept/datasets/transform.py",
    "pointcept/datasets/utils.py",
    "pointcept/models/default.py",
    "pointcept/engines/test.py",
    "pointcept/datasets/scannetpp.py",
    "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py",
)


def sha(path, block=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for chunk in iter(lambda: stream.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stat_iso(path):
    value = os.stat(str(path))
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(value.st_mtime))
    zone = time.strftime("%z", time.localtime(value.st_mtime))
    return stamp + zone[:3] + ":" + zone[3:]


def py_git(args):
    try:
        result = subprocess.run(["git", "-C", str(REPO)] + args, capture_output=True,
                                text=True, timeout=30)
    except BaseException as exc:
        return "error:" + type(exc).__name__
    if result.returncode:
        return "rc%d:%s" % (result.returncode, (result.stdout + result.stderr).strip()[:200])
    return result.stdout.strip()


out = {
    "schema_version": 1,
    "attempt": "source_bytes_attempt1",
    "executed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "host": os.uname().nodename,
    "policy": "read-only; streaming SHA-256; CPU only; no torch.load; no GPU; no remote writes",
    "ledger": {"path": str(LEDGER), "expected": LEDGER_SHA, "actual": sha(LEDGER),
               "match": sha(LEDGER) == LEDGER_SHA},
    "manifest": {"path": str(MANIFEST), "expected": MANIFEST_SHA, "actual": sha(MANIFEST),
                 "match": sha(MANIFEST) == MANIFEST_SHA},
}
ledger = json.load(open(str(LEDGER), encoding="utf-8"))
manifest = json.load(open(str(MANIFEST), encoding="utf-8"))
mismatch = []
for relative, digest in manifest["code"].items():
    path = ROOT / "bundle_v1" / relative
    actual = sha(path) if path.is_file() else None
    if actual != digest:
        mismatch.append(dict(path=relative, expected=digest, actual=actual))
out["bundle"] = {"file_count": len(manifest["code"]), "mismatch": mismatch}

entries = {}
for key in sorted(ledger["entries"]):
    entry = ledger["entries"][key]
    if not key.startswith("scpp"):
        continue
    row = {"dataset": entry["dataset"], "shot": entry["shot"], "regis": entry["regis"],
           "num_classes": entry["num_classes"], "num_base": entry["num_base"],
           "data_root": entry["data_root"]}
    for name in ("config", "checkpoint", "support"):
        path = Path(entry[name + "_path"])
        expected = entry[name + "_sha256"]
        actual = sha(path) if path.is_file() else None
        row[name] = {"path": str(path), "exists": path.is_file(),
                     "bytes": path.stat().st_size if path.is_file() else None,
                     "mtime": stat_iso(path) if path.is_file() else None,
                     "expected": expected, "actual": actual, "match": actual == expected}
    path = Path(entry["original_config_path"])
    actual = sha(path) if path.is_file() else None
    row["original_config"] = {"path": str(path), "exists": path.is_file(),
                              "bytes": path.stat().st_size if path.is_file() else None,
                              "expected": entry["config_sha256"], "actual": actual,
                              "match": actual == entry["config_sha256"]}
    sources = {}
    for relative in SOURCES:
        path = REPO / relative
        expected = entry["source_sha256"][relative]
        actual = sha(path) if path.is_file() else None
        sources[relative] = {"expected": expected, "actual": actual, "match": actual == expected}
    row["source_sha256"] = sources
    entries[key] = row
out["entries"] = entries

live = {}
for relative in SOURCES:
    path = REPO / relative
    live[relative] = {"exists": path.is_file(),
                      "bytes": path.stat().st_size if path.is_file() else None,
                      "sha256": sha(path) if path.is_file() else None}
out["live_sources"] = live

extension = REPO / "dual_teacher_v4/hop3d_extensions.py"
text = extension.read_text(encoding="utf-8", errors="ignore") if extension.is_file() else ""
class_line = None
class_source = []
for number, line in enumerate(text.splitlines(), 1):
    if "class ScanNetPPDataset_DualTeacherAnchorTrain" in line:
        class_line = number
        class_source = text.splitlines()[number - 1:number + 12]
        break
out["training_channel_source"] = {
    "path": str(extension),
    "exists": extension.is_file(),
    "bytes": extension.stat().st_size if extension.is_file() else None,
    "sha256": sha(extension) if extension.is_file() else None,
    "mtime": stat_iso(extension) if extension.is_file() else None,
    "class_line": class_line,
    "class_header": class_source[0] if class_source else None,
    "in_source_ledger": any("hop3d_extensions.py" in k for e in entries.values() for k in e["source_sha256"]),
    "in_bundle_manifest": any("hop3d_extensions.py" in k for k in manifest["code"]),
    "git_head": py_git(["log", "-1", "--format=%H %ci", "--", "dual_teacher_v4/hop3d_extensions.py"]),
    "git_status": py_git(["status", "--porcelain", "--", "dual_teacher_v4/hop3d_extensions.py"]),
}

checkpoints = [row["checkpoint"] for row in entries.values()]
out["summary"] = {
    "entries": len(entries),
    "checkpoints": len(checkpoints),
    "checkpoint_total_bytes": sum(row["bytes"] for row in checkpoints),
    "checkpoint_match": sum(1 for row in checkpoints if row["match"]),
    "config_match": sum(1 for row in entries.values() if row["config"]["match"]),
    "original_config_match": sum(1 for row in entries.values() if row["original_config"]["match"]),
    "support_match": sum(1 for row in entries.values() if row["support"]["match"]),
    "source_file_checks": sum(len(row["source_sha256"]) for row in entries.values()),
    "source_file_match": sum(1 for row in entries.values()
                             for value in row["source_sha256"].values() if value["match"]),
}
out["summary"]["all_match"] = (
    out["ledger"]["match"] and out["manifest"]["match"] and not mismatch
    and all(row["match"] for row in checkpoints)
    and all(row[k]["match"] for row in entries.values() for k in ("config", "original_config", "support"))
    and all(value["match"] for row in entries.values() for value in row["source_sha256"].values())
)
print(json.dumps(out, ensure_ascii=False, indent=1))
'''


def main():
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "a800",
         "/usr/bin/python3.10 -I -B -"],
        input=REMOTE, text=True, encoding="utf-8", capture_output=True, timeout=1800)
    if result.returncode:
        sys.stderr.write(result.stderr)
        return result.returncode
    value = json.loads(result.stdout)
    if OUT.exists():
        print(json.dumps(value, ensure_ascii=False, indent=1))
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=1, allow_nan=False)
        stream.write("\n")
    print(json.dumps(value["summary"], ensure_ascii=False))
    return 0 if value["summary"]["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
