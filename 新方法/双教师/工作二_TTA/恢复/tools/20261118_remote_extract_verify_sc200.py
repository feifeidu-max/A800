#!/usr/bin/env python3
"""Remote-safe extraction + per-member SHA verification for the 14 original sc200 archives.

Runs on the A800 server with: python3 -I -B
No archive content is executed. Only stdlib. Members are validated and written with
O_CREAT|O_EXCL|O_NOFOLLOW (never overwrite, never follow symlinks). Extraction refuses
any pre-existing destination. No npz/json payload is parsed beyond the seal report.

Usage:
  python3 -I -B 20261118_remote_extract_verify_sc200.py \
      --target /path/to/sc200_k5_original_archive_restore_v1 \
      --manifest /path/to/manifest.json \
      --receipt /path/to/receipts/restore_receipt.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import posixpath
import socket
import sys
import tarfile
import time
import traceback

CHUNK = 1 << 20
ALLOWED_TYPES = {tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def safe_rel(member_name: str) -> str:
    """Return normalized POSIX relative path or raise ValueError."""
    if not member_name:
        raise ValueError("empty member name")
    if "\x00" in member_name:
        raise ValueError("NUL in member name")
    if "\\" in member_name:
        raise ValueError("backslash in member name")
    if member_name.startswith("/") or posixpath.isabs(member_name):
        raise ValueError("absolute member path")
    parts = member_name.split("/")
    if any(p == ".." for p in parts):
        raise ValueError("dotdot component")
    rel = posixpath.normpath(member_name)
    if rel in ("", ".", "..") or rel.startswith("../") or rel.startswith("/"):
        if rel == ".":
            return "."
        raise ValueError(f"unsafe normalized path {rel!r}")
    return rel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--only-slug", default=None)
    args = ap.parse_args()

    target = os.path.abspath(args.target)
    manifest_bytes = open(args.manifest, "rb").read()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("local_status") != "ok" or manifest.get("problems"):
        raise SystemExit("manifest is not clean; refusing to extract")

    started = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    t_start = time.time()
    arch_receipts = []
    failures = 0

    selected = [a for a in manifest["archives"] if args.only_slug in (None, a["slug"])]
    if not selected:
        raise SystemExit(f"no archives matched --only-slug {args.only_slug!r}")

    for a in selected:
        slug = a["slug"]
        rec = {
            "index": a["index"],
            "slug": slug,
            "registration": a["registration"],
            "seed": a["seed"],
            "kind": a["kind"],
            "archive_rel": a["archive_rel"],
            "extract_rel": a["extract_rel"],
            "status": "started",
            "errors": [],
            "warnings": [],
            "started": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        t0 = time.time()
        try:
            archive_path = os.path.join(target, a["archive_rel"])
            seal_path = os.path.join(target, a["seal_rel"])
            extract_dir = os.path.join(target, a["extract_rel"])

            if os.path.lexists(extract_dir):
                raise RuntimeError(f"destination already exists: {extract_dir}")
            for p in (archive_path, seal_path):
                if not os.path.isfile(p) or os.path.islink(p):
                    raise RuntimeError(f"missing/irregular input: {p}")

            abytes = os.path.getsize(archive_path)
            rec["archive_bytes_actual"] = abytes
            rec["archive_bytes_expected"] = a["archive_bytes"]
            if abytes != a["archive_bytes"]:
                raise RuntimeError(f"archive bytes {abytes} != {a['archive_bytes']}")
            asha = sha256_file(archive_path)
            rec["archive_sha256_actual"] = asha
            rec["archive_sha256_expected"] = a["archive_sha256_report"]
            if asha != a["archive_sha256_report"]:
                raise RuntimeError(f"archive sha256 mismatch: {asha}")

            ssha = sha256_file(seal_path)
            rec["seal_sha256_actual"] = ssha
            rec["seal_sha256_expected"] = a["seal_sha256_local"]
            if ssha != a["seal_sha256_local"]:
                raise RuntimeError(f"seal sha256 mismatch: {ssha}")
            seal = json.load(open(seal_path, encoding="utf-8"))
            seal_files = seal.get("files")
            if not isinstance(seal_files, dict) or len(seal_files) != a["seal_member_count"]:
                raise RuntimeError("seal files map missing or count mismatch")

            os.makedirs(extract_dir, exist_ok=False)
            member_total = 0
            reg_files = 0
            dirs = 0
            rejected = []
            file_hashes = {}  # rel -> sha256
            embedded_matches = []

            with tarfile.open(archive_path, mode="r:gz") as tf:
                for m in tf:
                    member_total += 1
                    try:
                        rel = safe_rel(m.name)
                    except ValueError as e:
                        rejected.append({"name": m.name, "reason": str(e)})
                        continue
                    if m.issym() or m.islnk() or m.isdev() or m.isfifo() or (m.type not in ALLOWED_TYPES):
                        rejected.append({"name": m.name, "reason": f"non-regular type {m.type!r}"})
                        continue
                    if m.isdir():
                        if rel == ".":
                            dirs += 1
                            continue
                        dest = os.path.join(extract_dir, *rel.split("/"))
                        os.makedirs(dest, exist_ok=True)
                        dirs += 1
                        continue
                    if not m.isreg():
                        rejected.append({"name": m.name, "reason": "not regular file"})
                        continue
                    if m.size < 0:
                        rejected.append({"name": m.name, "reason": "negative size"})
                        continue
                    dest = os.path.join(extract_dir, *rel.split("/"))
                    parent = os.path.dirname(dest)
                    if parent:
                        os.makedirs(parent, exist_ok=True)
                    fd = os.open(
                        dest,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                        0o644,
                    )
                    h = hashlib.sha256()
                    written = 0
                    with os.fdopen(fd, "wb") as out:
                        src = tf.extractfile(m)
                        if src is None:
                            raise RuntimeError(f"cannot read member {m.name}")
                        while True:
                            b = src.read(CHUNK)
                            if not b:
                                break
                            out.write(b)
                            h.update(b)
                            written += len(b)
                    if written != m.size:
                        raise RuntimeError(f"size mismatch for {m.name}: {written} != {m.size}")
                    try:
                        os.utime(dest, (m.mtime, m.mtime))
                    except OSError:
                        pass
                    file_hashes[rel] = h.hexdigest()
                    reg_files += 1
                    # Compare an embedded seal file to the uploaded/verified seal.
                    if posixpath.basename(rel) == a["seal_name"]:
                        embedded_matches.append((rel, h.hexdigest()))

            if rejected:
                raise RuntimeError(f"rejected {len(rejected)} unsafe/non-regular members: {rejected[:3]}")

            rec["tar_member_total"] = member_total
            rec["tar_regular_files"] = reg_files
            rec["tar_dir_members"] = dirs
            rec["expected_regular_files"] = a["expected_regular_files"]
            rec["expected_dir_members"] = a["expected_dir_members"]
            if reg_files != a["expected_regular_files"]:
                raise RuntimeError(f"regular file count {reg_files} != {a['expected_regular_files']}")
            if dirs != a["expected_dir_members"]:
                raise RuntimeError(f"dir count {dirs} != {a['expected_dir_members']}")

            # Seal verification: match seal keys by exact rel or unique basename.
            by_base = {}
            for rel in file_hashes:
                by_base.setdefault(posixpath.basename(rel), []).append(rel)
            missing = []
            mismatched = []
            verified = 0
            sealed_rels = set()
            for key, expect in seal_files.items():
                if "/" in key:
                    cands = [posixpath.normpath(key)] if posixpath.normpath(key) in file_hashes else []
                else:
                    cands = by_base.get(key, [])
                if len(cands) != 1:
                    missing.append({"key": key, "reason": f"{len(cands)} matching extracted files"})
                    continue
                rel = cands[0]
                sealed_rels.add(rel)
                got = file_hashes[rel]
                if got != expect:
                    mismatched.append({"key": key, "rel": rel, "expected": expect, "actual": got})
                else:
                    verified += 1
            unsealed = sorted(set(file_hashes) - sealed_rels)
            rec["seal_expected"] = len(seal_files)
            rec["seal_verified"] = verified
            rec["seal_missing_in_extract"] = missing
            rec["seal_mismatched"] = mismatched
            rec["unsealed_members"] = unsealed
            rec["expected_unsealed_count"] = a["expected_unsealed_count"]
            if missing or mismatched:
                raise RuntimeError(
                    f"seal verification failed: missing={len(missing)} mismatched={len(mismatched)}"
                )
            if verified != a["seal_member_count"]:
                raise RuntimeError(f"verified {verified} != seal count {a['seal_member_count']}")
            if len(unsealed) != a["expected_unsealed_count"]:
                raise RuntimeError(
                    f"unsealed count {len(unsealed)} != expected {a['expected_unsealed_count']}"
                )

            # Embedded seal file must be byte-identical to the uploaded seal.
            rec["embedded_seal_candidates"] = [{"rel": r, "sha256": h} for r, h in embedded_matches]
            rec["embedded_seal_sha_match"] = any(h == a["seal_sha256_local"] for _, h in embedded_matches)
            if not rec["embedded_seal_sha_match"]:
                raise RuntimeError("embedded seal member not byte-identical to verified seal")

            # Deterministic per-member digest.
            mh = hashlib.sha256()
            for rel in sorted(file_hashes):
                mh.update(rel.encode("utf-8"))
                mh.update(b"\0")
                mh.update(file_hashes[rel].encode("ascii"))
                mh.update(b"\n")
            rec["member_manifest_sha256"] = mh.hexdigest()
            rec["member_manifest_count"] = len(file_hashes)

            # Durable per-member manifest for audit.
            mmdir = os.path.join(target, "receipts", "members")
            os.makedirs(mmdir, exist_ok=True)
            mmpath = os.path.join(mmdir, f"{slug}.sha256")
            if os.path.exists(mmpath):
                raise RuntimeError(f"refusing to overwrite {mmpath}")
            with open(mmpath, "w", encoding="utf-8", newline="\n") as f:
                for rel in sorted(file_hashes):
                    f.write(f"{file_hashes[rel]}  {rel}\n")
            rec["member_manifest_file"] = os.path.relpath(mmpath, target)

            rec["status"] = "restored_and_seal_verified"
        except Exception as e:  # noqa: BLE001 - receipt must capture failures
            failures += 1
            rec["status"] = "failed"
            rec["errors"].append(f"{type(e).__name__}: {e}")
            rec["traceback"] = traceback.format_exc(limit=5)
        finally:
            rec["elapsed_s"] = round(time.time() - t0, 2)
            rec["finished"] = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
        arch_receipts.append(rec)
        print(f"[{rec['status']}] {slug} files={rec.get('tar_regular_files')} seal={rec.get('seal_verified')} "
              f"unsealed={len(rec.get('unsealed_members', []))} {rec['elapsed_s']}s", flush=True)

    receipt = {
        "schema_version": 1,
        "kind": "sc200_k5_original_archive_restore_receipt",
        "target": target,
        "host": socket.gethostname(),
        "user": os.environ.get("USER") or os.environ.get("LOGNAME"),
        "python": sys.version.split()[0],
        "manifest_path": args.manifest,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "started": started,
        "finished": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t_start, 2),
        "archives_total": len(arch_receipts),
        "archives_ok": len(arch_receipts) - failures,
        "archives_failed": failures,
        "total_regular_files": sum(r.get("tar_regular_files", 0) for r in arch_receipts),
        "total_seal_verified": sum(r.get("seal_verified", 0) for r in arch_receipts),
        "total_unsealed": sum(len(r.get("unsealed_members", [])) for r in arch_receipts),
        "total_member_bytes": sum(r.get("archive_bytes_actual", 0) for r in arch_receipts),
        "status": "restored_and_verified" if failures == 0 else "failed",
        "archives": arch_receipts,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.receipt)), exist_ok=True)
    if os.path.exists(args.receipt):
        raise SystemExit(f"refusing to overwrite receipt {args.receipt}")
    with open(args.receipt, "w", encoding="utf-8", newline="\n") as f:
        json.dump(receipt, f, ensure_ascii=False, indent=1)
        f.write("\n")

    print(json.dumps({k: receipt[k] for k in (
        "status", "archives_total", "archives_ok", "archives_failed",
        "total_regular_files", "total_seal_verified", "total_unsealed", "elapsed_s")},
        ensure_ascii=False), flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
