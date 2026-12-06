#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fetch the 20 final student checkpoints from `ssh a800` into a local backup tree.

Design constraints:
  * read-only on the remote side: only `stat` and `cat` are issued;
  * one fresh SSH session per file (and a separate short session for `stat`);
  * stream to `<key>/model_last.pth.partial`, verify byte count and SHA-256,
    then atomically rename to `<key>/model_last.pth`;
  * at most 2 concurrent SSH processes;
  * never overwrite an existing final file: if it exists and does not match the
    ledger it is recorded as a conflict and left untouched;
  * failures are retried, verified files are skipped on rerun;
  * every file gets an append-only log under `<out>/_logs/`;
  * emits `<out>/manifest.json` with 20 entries (path / sha256 / bytes / status).

No credentials are printed or written. The SSH alias `a800` is expected to be
configured in ~/.ssh/config (ProxyCommand handles the jump host).
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

CHUNK = 4 * 1024 * 1024
PROGRESS_STEP = 128 * 1024 * 1024
FINAL_NAME = "model_last.pth"

_LOG_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_MANIFEST_LOCK = threading.Lock()
_STATE = {}
_RUN_LOG = None


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def fmt_bytes(n):
    return f"{n} B ({n / 2**30:.3f} GiB)"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def log(msg, key=None):
    line = f"[{now_iso()}] {msg}"
    with _LOG_LOCK:
        if _RUN_LOG is not None:
            with open(_RUN_LOG, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        if key:
            with open(_RUN_LOG.parent / f"{key}.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        try:
            print(line, flush=True)
        except Exception:
            pass


def ssh_base(args):
    return [
        args.ssh,
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=4",
        args.host,
    ]


def remote_stat(args, remote_path, timeout=120):
    """Return (ok, size_or_error). Uses one fresh SSH session."""
    cmd = ssh_base(args) + ["stat", "-c", "%s", remote_path]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return False, f"stat spawn failed: {exc}"
    if p.returncode != 0:
        err = p.stderr.decode("utf-8", "replace").strip()
        return False, f"stat rc={p.returncode}: {err[:500]}"
    out = p.stdout.decode("utf-8", "replace").strip()
    if not out.isdigit():
        return False, f"stat returned non-numeric: {out[:200]!r}"
    return True, int(out)


def existing_status(final_path, expected_bytes, expected_sha):
    """Return (state, sha, bytes); state in {'absent','match','conflict'}."""
    if not final_path.exists():
        return "absent", None, None
    if not final_path.is_file():
        return "conflict", None, None
    size = final_path.stat().st_size
    if size != expected_bytes:
        return "conflict", None, size
    digest = sha256_file(final_path)
    if digest != expected_sha:
        return "conflict", digest, size
    return "match", digest, size


def write_manifest(args, ledger_sha, target_root, started_at):
    with _STATE_LOCK:
        entries = [dict(_STATE[k]) for k in _STATE]
    entries.sort(key=lambda e: e["order"])
    total = len(entries)
    verified = sum(1 for e in entries if e["status"].startswith("verified"))
    failed = sum(1 for e in entries if e["status"] == "failed")
    conflict = sum(1 for e in entries if e["status"] == "conflict")
    manifest = {
        "schema_version": 1,
        "created_at": now_iso(),
        "started_at": started_at,
        "source_ledger": str(Path(args.ledger).resolve()),
        "source_ledger_sha256": ledger_sha,
        "ssh_host": args.host,
        "target_root": str(target_root.resolve()),
        "summary": {
            "total": total,
            "verified": verified,
            "failed": failed,
            "conflict": conflict,
            "verified_bytes": sum(
                e["local_bytes"] or 0
                for e in entries
                if e["status"].startswith("verified")
            ),
            "expected_total_bytes": sum(e["source_bytes"] for e in entries),
        },
        "entries": entries,
    }
    with _MANIFEST_LOCK:
        tmp = target_root / "manifest.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target_root / "manifest.json")
    return manifest


def fetch_one(args, entry, ledger_sha, started_at):
    key = entry["key"]
    order = entry["order"]
    source_path = entry["checkpoint_path"]
    expected_bytes = int(entry["checkpoint_bytes"])
    expected_sha = entry["checkpoint_sha256"]
    final_path = Path(args.out_dir) / key / FINAL_NAME
    partial_path = final_path.with_name(FINAL_NAME + ".partial")
    t0 = time.time()

    record = {
        "order": order,
        "key": key,
        "source_path": source_path,
        "source_bytes": expected_bytes,
        "source_sha256": expected_sha,
        "local_path": str(final_path.resolve()) if final_path.exists() else str(final_path),
        "local_bytes": None,
        "local_sha256": None,
        "status": "pending",
        "attempts": 0,
        "seconds": None,
        "error": None,
    }

    size_hint = 0
    if final_path.exists():
        size_hint = final_path.stat().st_size

    with _STATE_LOCK:
        _STATE[key] = record
    write_manifest(args, ledger_sha, Path(args.out_dir), started_at)

    log(f"{key}: start source={source_path} expected={fmt_bytes(expected_bytes)}", key)
    if size_hint:
        log(f"{key}: existing final file found, size={fmt_bytes(size_hint)}; will not overwrite", key)

    # 1) Existing final file: accept only exact match; otherwise conflict.
    state, digest, size = existing_status(final_path, expected_bytes, expected_sha)
    if state == "match":
        record.update(
            local_path=str(final_path.resolve()),
            local_bytes=size,
            local_sha256=digest,
            status="verified_existing",
            seconds=round(time.time() - t0, 3),
        )
        with _STATE_LOCK:
            _STATE[key] = record
        write_manifest(args, ledger_sha, Path(args.out_dir), started_at)
        log(f"{key}: verified (existing file, sha={digest})", key)
        return record
    if state == "conflict":
        record.update(
            local_path=str(final_path.resolve()),
            local_bytes=size,
            local_sha256=digest,
            status="conflict",
            seconds=round(time.time() - t0, 3),
            error="existing final file does not match ledger; left untouched",
        )
        with _STATE_LOCK:
            _STATE[key] = record
        write_manifest(args, ledger_sha, Path(args.out_dir), started_at)
        log(f"{key}: CONFLICT existing final file mismatched; left untouched", key)
        return record

    final_path.parent.mkdir(parents=True, exist_ok=True)

    # 2) Remote size check (new session; read-only).
    ok, remote_info = remote_stat(args, source_path)
    if not ok:
        record.update(status="failed", error=remote_info, seconds=round(time.time() - t0, 3))
        with _STATE_LOCK:
            _STATE[key] = record
        write_manifest(args, ledger_sha, Path(args.out_dir), started_at)
        log(f"{key}: remote stat FAILED: {remote_info}", key)
        return record
    remote_bytes = remote_info
    if remote_bytes != expected_bytes:
        msg = f"remote size {remote_bytes} != ledger {expected_bytes}"
        record.update(status="failed", error=msg, seconds=round(time.time() - t0, 3))
        with _STATE_LOCK:
            _STATE[key] = record
        write_manifest(args, ledger_sha, Path(args.out_dir), started_at)
        log(f"{key}: SIZE MISMATCH, refusing download: {msg}", key)
        return record
    log(f"{key}: remote size ok ({remote_bytes})", key)

    if args.preflight:
        record.update(status="preflight_ok", seconds=round(time.time() - t0, 3))
        with _STATE_LOCK:
            _STATE[key] = record
        write_manifest(args, ledger_sha, Path(args.out_dir), started_at)
        return record

    # 3) Streaming download with retries.
    last_error = None
    for attempt in range(1, args.retries + 1):
        record["attempts"] = attempt
        if partial_path.exists():
            partial_path.unlink()
        stderr_path = Path(args.out_dir) / "_logs" / f"{key}.attempt{attempt}.stderr.log"
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        attempt_start = time.time()
        log(f"{key}: attempt {attempt}/{args.retries} -> {partial_path.name}", key)

        cmd = ssh_base(args) + ["cat", source_path]
        digest = hashlib.sha256()
        written = 0
        proc = None
        timed_out = False
        try:
            with open(partial_path, "wb") as out, open(stderr_path, "wb") as err:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0)
                killed = {"flag": False}

                def _kill():
                    killed["flag"] = True
                    try:
                        proc.kill()
                    except Exception:
                        pass

                watchdog = threading.Timer(args.attempt_timeout, _kill)
                watchdog.daemon = True
                watchdog.start()
                last_report = 0
                try:
                    while True:
                        block = proc.stdout.read(CHUNK)
                        if not block:
                            break
                        out.write(block)
                        digest.update(block)
                        written += len(block)
                        if written - last_report >= PROGRESS_STEP:
                            last_report = written
                            elapsed = max(time.time() - attempt_start, 1e-6)
                            log(
                                f"{key}: {written / 2**30:.3f}/{expected_bytes / 2**30:.3f} GiB "
                                f"({written * 8 / elapsed / 1e6:.1f} Mbit/s)",
                                key,
                            )
                finally:
                    watchdog.cancel()
                    if proc.stdout is not None:
                        proc.stdout.close()
                rc = proc.wait()
                timed_out = killed["flag"]
        except Exception as exc:  # noqa: BLE001
            last_error = f"attempt {attempt} spawn/read error: {exc}"
            log(f"{key}: {last_error}", key)
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=10)
                except Exception:
                    pass
            if partial_path.exists():
                partial_path.unlink()
            continue

        err_text = ""
        try:
            err_text = stderr_path.read_text(encoding="utf-8", errors="replace").strip()
        except Exception:
            pass
        elapsed = max(time.time() - attempt_start, 1e-6)
        got_sha = digest.hexdigest()

        if timed_out:
            last_error = f"attempt {attempt} timed out after {args.attempt_timeout}s"
        elif rc != 0:
            last_error = f"attempt {attempt} ssh cat rc={rc}: {err_text[:400]}"
        elif written != expected_bytes:
            last_error = f"attempt {attempt} bytes {written} != expected {expected_bytes}"
        elif got_sha != expected_sha:
            last_error = f"attempt {attempt} sha {got_sha} != expected {expected_sha}"
        else:
            os.replace(partial_path, final_path)
            record.update(
                local_path=str(final_path.resolve()),
                local_bytes=written,
                local_sha256=got_sha,
                status="verified",
                attempts=attempt,
                seconds=round(time.time() - t0, 3),
                error=None,
            )
            with _STATE_LOCK:
                _STATE[key] = record
            write_manifest(args, ledger_sha, Path(args.out_dir), started_at)
            log(
                f"{key}: VERIFIED sha={got_sha} bytes={written} "
                f"in {elapsed:.1f}s; renamed to {FINAL_NAME}",
                key,
            )
            return record

        log(f"{key}: attempt {attempt} failed: {last_error}", key)
        if partial_path.exists():
            partial_path.unlink()
        if attempt < args.retries:
            time.sleep(min(10 * attempt, 30))

    record.update(
        status="failed",
        attempts=args.retries,
        seconds=round(time.time() - t0, 3),
        error=last_error,
    )
    with _STATE_LOCK:
        _STATE[key] = record
    write_manifest(args, ledger_sha, Path(args.out_dir), started_at)
    log(f"{key}: FAILED after {args.retries} attempts: {last_error}", key)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", required=True, help="source_ledger.json from the recovery package")
    ap.add_argument("--out-dir", required=True, help="backup root, e.g. .../20261118_final_students_backup_v1")
    ap.add_argument("--host", default="a800", help="ssh alias (default: a800)")
    ap.add_argument("--ssh", default=shutil.which("ssh") or "ssh", help="ssh executable")
    ap.add_argument("--jobs", type=int, default=2, help="concurrent file transfers, max 2")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--attempt-timeout", type=int, default=3600)
    ap.add_argument("--only", default="", help="comma-separated keys (rerun subset)")
    ap.add_argument("--preflight", action="store_true", help="check remote sizes/local conflicts only")
    args = ap.parse_args()

    if not 1 <= args.jobs <= 2:
        raise SystemExit("--jobs must be 1 or 2 (task cap: max 2 concurrent SSH)")
    if args.retries < 1:
        raise SystemExit("--retries must be >= 1")

    global _RUN_LOG
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logs_dir = out_root / "_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    _RUN_LOG = logs_dir / "run.log"

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ledger_path = Path(args.ledger)
    ledger_sha = sha256_file(ledger_path)
    with open(ledger_path, "r", encoding="utf-8") as f:
        ledger = json.load(f)
    raw_entries = ledger.get("entries")
    if not isinstance(raw_entries, dict) or not raw_entries:
        raise SystemExit("ledger has no entries dict")
    keys = list(raw_entries)
    if args.only:
        wanted = [k.strip() for k in args.only.split(",") if k.strip()]
        missing = [k for k in wanted if k not in raw_entries]
        if missing:
            raise SystemExit(f"--only keys not in ledger: {missing}")
        keys = wanted

    entries = []
    for order, key in enumerate(keys):
        v = raw_entries[key]
        for field in ("checkpoint_path", "checkpoint_bytes", "checkpoint_sha256"):
            if field not in v:
                raise SystemExit(f"ledger entry {key} missing {field}")
        if len(str(v["checkpoint_sha256"])) != 64:
            raise SystemExit(f"ledger entry {key} bad sha256")
        entries.append(
            {
                "order": order,
                "key": key,
                "checkpoint_path": v["checkpoint_path"],
                "checkpoint_bytes": int(v["checkpoint_bytes"]),
                "checkpoint_sha256": str(v["checkpoint_sha256"]),
            }
        )

    started_at = now_iso()

    # Rerunning a subset: keep already-recorded entries from the prior manifest,
    # so the manifest always describes the whole ledger rather than only --only keys.
    if args.only:
        prior_path = out_root / "manifest.json"
        if prior_path.exists():
            try:
                with open(prior_path, "r", encoding="utf-8") as f:
                    prior = json.load(f)
                for rec in prior.get("entries", []):
                    k = rec.get("key")
                    if k and k not in keys and k in raw_entries:
                        _STATE[k] = rec
                log(f"preloaded {len(_STATE)} prior manifest entries for subset rerun")
            except Exception as exc:  # noqa: BLE001
                log(f"warning: could not preload prior manifest: {exc}")

    log(
        f"run start host={args.host} ledger={ledger_path} ledger_sha={ledger_sha} "
        f"entries={len(entries)} jobs={args.jobs} preflight={args.preflight}"
    )

    # Disk-space safety: need remaining expected bytes plus 1 GiB headroom.
    free = shutil.disk_usage(out_root).free
    needed = 0
    for e in entries:
        final_path = out_root / e["key"] / FINAL_NAME
        if final_path.exists() and final_path.is_file() and final_path.stat().st_size == e["checkpoint_bytes"]:
            continue
        needed += e["checkpoint_bytes"]
    log(f"disk free={fmt_bytes(free)} needed={fmt_bytes(needed)}")
    if not args.preflight and free < needed + 1024**3:
        raise SystemExit(f"insufficient disk: free={free} needed={needed}+1GiB")

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(fetch_one, args, e, ledger_sha, started_at): e["key"]
            for e in entries
        }
        for fut in as_completed(futures):
            key = futures[fut]
            try:
                rec = fut.result()
                log(f"{key}: result status={rec['status']}")
            except Exception as exc:  # noqa: BLE001
                log(f"{key}: worker crashed: {exc}")
                with _STATE_LOCK:
                    if key in _STATE:
                        _STATE[key]["status"] = "failed"
                        _STATE[key]["error"] = f"worker crashed: {exc}"
                write_manifest(args, ledger_sha, out_root, started_at)

    manifest = write_manifest(args, ledger_sha, out_root, started_at)
    summary = manifest["summary"]
    log(f"run end summary={json.dumps(summary, ensure_ascii=False)}")
    ok = summary["verified"] == summary["total"] and summary["conflict"] == 0
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
