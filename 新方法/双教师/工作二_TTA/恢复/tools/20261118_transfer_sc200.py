#!/usr/bin/env python3
"""Paced transfer of the 14 original sc200 archives to the new recovery target.

Paused-safe design:
- max 2 concurrent transfers (default), 3 s stagger between connection starts
- upload goes to incoming/<slug>.bundle.tar.gz.part-<pid>-<n> (never the final name)
- remote size+SHA256 must match the verified manifest before an atomic no-overwrite rename
- if the final archive already exists and matches, it is skipped (never overwritten)
- on first hard failure no new transfers are launched; in-flight ones finish; parts are kept

Run only after ssh a800 is confirmed working:
  python -I -B 20261118_transfer_sc200.py [--dry-run] [--max-concurrent 2] [--only-slug SLUG]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as _dt
import json
import os
import subprocess
import sys
import threading
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(TOOLS, "20261118_sc200_restore_manifest.json")
TARGET = "/chencen005/users/duqifei/work2_recovery_20261118_v1/backups/sc200_k5_original_archive_restore_v1"
LOG = os.path.join(TOOLS, "20261118_sc200_transfer_log.txt")

_abort = threading.Event()
_log_lock = threading.Lock()
_seq = 0
_seq_lock = threading.Lock()


def log(msg: str) -> None:
    line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    with _log_lock:
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")


def run(cmd, cwd=None, timeout=None, stdin_devnull=True, capture=True):
    return subprocess.run(
        cmd,
        cwd=cwd,
        timeout=timeout,
        stdin=subprocess.DEVNULL if stdin_devnull else None,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=False,
    )


def ssh(cmd: str, timeout: int = 60):
    return run(["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "a800", cmd], timeout=timeout)


def remote_stat(path: str):
    p = path.replace("'", "'\"'\"'")
    r = ssh(f"if [ -e '{p}' ]; then stat -c %s '{p}'; sha256sum '{p}'; else echo MISSING; fi")
    out = (r.stdout or b"").decode("utf-8", "replace").strip()
    return r.returncode, out


def transfer_one(a, max_concurrent: int):
    global _seq
    slug = a["slug"]
    if _abort.is_set():
        return {"slug": slug, "status": "aborted_before_start"}
    local = a["archive_local"]
    final_rel = a["archive_rel"]
    final_abs = f"{TARGET}/{final_rel}"
    base = os.path.basename(local)  # ASCII "bundle.tar.gz"; cwd is the Chinese dir
    local_dir = os.path.dirname(local)

    # Skip only if a previously completed+verified final file is present and matches.
    rc, out = remote_stat(final_abs)
    if rc != 0:
        return {"slug": slug, "status": "failed_preflight", "detail": out}
    if out != "MISSING":
        lines = out.splitlines()
        if len(lines) >= 2 and lines[0].isdigit() and lines[1].split()[0] == a["archive_sha256_report"]:
            return {"slug": slug, "status": "already_present_verified", "bytes": int(lines[0])}
        return {"slug": slug, "status": "failed_existing_mismatch", "detail": out[:300]}

    with _seq_lock:
        _seq += 1
        n = _seq
    part_rel = f"incoming/{slug}.bundle.tar.gz.part-{os.getpid()}-{n}"
    part_abs = f"{TARGET}/{part_rel}"

    time.sleep(1.0 + 0.5 * (n % max_concurrent))
    if _abort.is_set():
        return {"slug": slug, "status": "aborted_before_start"}

    t0 = time.time()
    try:
        r = run(
            ["scp", "-q", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "--", base, f"a800:{part_abs}"],
            cwd=local_dir,
            timeout=3600,
        )
        if r.returncode != 0:
            return {"slug": slug, "status": "failed_scp", "detail": (r.stderr or b"").decode("utf-8", "replace")[-500:]}
        dt = time.time() - t0

        rc, out = remote_stat(part_abs)
        lines = out.splitlines() if out != "MISSING" else []
        if rc != 0 or len(lines) < 2:
            return {"slug": slug, "status": "failed_remote_stat", "detail": out[:300]}
        rbytes = int(lines[0])
        rsha = lines[1].split()[0]
        if rbytes != a["archive_bytes"]:
            return {"slug": slug, "status": "failed_size", "detail": f"{rbytes} != {a['archive_bytes']}"}
        if rsha != a["archive_sha256_report"]:
            return {"slug": slug, "status": "failed_sha", "detail": f"{rsha}"}

        p = part_abs.replace("'", "'\"'\"'")
        q = final_abs.replace("'", "'\"'\"'")
        r = ssh(f"if [ -e '{q}' ]; then echo EXISTS; exit 3; fi; mv -- '{p}' '{q}' && echo RENAMED")
        if r.returncode != 0 or b"RENAMED" not in (r.stdout or b""):
            return {
                "slug": slug,
                "status": "failed_rename",
                "detail": (r.stdout or b"").decode("utf-8", "replace")[:200],
            }
        mbps = (rbytes / (1 << 20)) / dt if dt > 0 else 0
        return {
            "slug": slug,
            "status": "transferred_verified",
            "bytes": rbytes,
            "sha256": rsha,
            "elapsed_s": round(dt, 2),
            "MBps": round(mbps, 2),
        }
    except subprocess.TimeoutExpired:
        return {"slug": slug, "status": "failed_timeout"}
    except Exception as e:  # noqa: BLE001
        return {"slug": slug, "status": f"failed_{type(e).__name__}", "detail": str(e)[:300]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-concurrent", type=int, default=2)
    ap.add_argument("--only-slug", default=None)
    args = ap.parse_args()
    if args.max_concurrent < 1 or args.max_concurrent > 2:
        raise SystemExit("max-concurrent must be 1 or 2")

    manifest = json.load(open(MANIFEST, encoding="utf-8"))
    if manifest.get("local_status") != "ok" or manifest.get("problems"):
        raise SystemExit("manifest not clean")
    todo = [a for a in manifest["archives"] if args.only_slug in (None, a["slug"])]
    if not todo:
        raise SystemExit("no matching archives")

    if args.dry_run:
        for a in todo:
            print(json.dumps({k: a[k] for k in ("slug", "archive_rel", "archive_bytes", "archive_sha256_report")},
                             ensure_ascii=False))
        return 0

    log(f"START target={TARGET} archives={len(todo)} concurrency={args.max_concurrent}")
    results = []
    with cf.ThreadPoolExecutor(max_workers=args.max_concurrent) as ex:
        futures = {}
        for a in todo:
            if _abort.is_set():
                results.append({"slug": a["slug"], "status": "aborted_before_start"})
                continue
            futures[ex.submit(transfer_one, a, args.max_concurrent)] = a["slug"]
            time.sleep(3.0)  # stagger connection starts
        for fut in cf.as_completed(futures):
            res = fut.result()
            results.append(res)
            log(f"{res['status']:>28} {res['slug']} " + json.dumps(
                {k: v for k, v in res.items() if k not in ("slug", "status")}, ensure_ascii=False))
            if res["status"].startswith("failed"):
                _abort.set()

    ok = sum(1 for r in results if r["status"] in ("transferred_verified", "already_present_verified"))
    failed = [r for r in results if r["status"].startswith("failed")]
    summary = {
        "status": "ok" if ok == len(todo) and not failed else "incomplete",
        "ok": ok,
        "total": len(todo),
        "failed": failed,
        "results": results,
    }
    log("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
