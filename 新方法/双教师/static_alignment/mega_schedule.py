#!/usr/bin/env python3
"""
Unified one-shot mega-scheduler for the ENTIRE remaining formal-cell matrix
(arm x regis, 3 GPUs 0-2). Replaces the three per-arm chain supervisors so all
work is queued and run from a single long-running launch.

Queue (FIFO):
  s0g   r4, r5            (already r1-3 done; r4 currently running -> detected)
  s0hon r2, r3, r4, r5    (r1 currently running on its GPU)
  s0h   r2, r3, r4, r5    (r1 currently running on its GPU)

Each GPU holds at most ONE cell (memory-safe). When a cell's log shows
"Eval result: Final" (or its process died stale), the GPU is freed and the next
queued cell is launched on it via /tmp/run_formal_cell_generic.sh <arm> <regis> <gpu>.
Dead cells are resumed-in-spirit by just launching the next queued cell (regis
are independent registrations; no weight dependency).

Manifest written to /chencen005/users/duqifei/mega_schedule_manifest.json.
"""
import os, time, json, subprocess, sys

ROOT = "/duqifei/duqifei/fewshot"
LDR  = "/tmp/run_formal_cell_generic.sh"
MAN  = "/chencen005/users/duqifei/mega_schedule_manifest.json"

# FIFO of remaining cells (order matters for pairing completeness speed)
QUEUE = []
for arm in ("s0g",):
    for r in (5,):
        QUEUE.append((arm, r))     # r4 is running now; only r5 queued
for arm in ("s0hon",):
    for r in (2,3,4,5):
        QUEUE.append((arm, r))
for arm in ("s0h",):
    for r in (2,3,4,5):
        QUEUE.append((arm, r))

def runid(arm, r):
    # NOTE: generic launcher uses non-aioff names for r>=2 (and s0g r2+).
    return "%s_formal_regis%d_scannet200_k5_20260819" % (arm, r)

def log_path(rid):
    return "%s/logs/%s/%s.train.out" % (ROOT, rid, rid)

def all_logs(rid):
    d = "%s/logs/%s" % (ROOT, rid)
    if not os.path.isdir(d):
        return []
    cands = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.startswith(rid + ".train") and f.endswith(".out")]
    return cands

def is_done(rid):
    for p in all_logs(rid):
        with open(p, encoding="utf-8", errors="ignore") as f:
            if "Eval result: Final" in f.read():
                return True
    return False

def any_proc(rid):
    # find pid in pid files (generic launcher writes pid)
    d = "%s/logs/%s" % (ROOT, rid)
    if not os.path.isdir(d):
        return False
    for f in os.listdir(d):
        if f.endswith(".pid"):
            try:
                pid = int(open(os.path.join(d, f)).read().strip())
                if os.path.exists("/proc/%d" % pid):
                    return True
            except Exception:
                pass
    return False

def stale(rid, age_s=1800):
    ps = all_logs(rid)
    return bool(ps) and (time.time() - max(os.path.getmtime(p) for p in ps)) > age_s and not is_done(rid)

def main():
    gpu_cells = {0: None, 1: None, 2: None}
    # seed with currently-running regis1 cells (detected via pid/proc)
    running_now = {"s0h": ("s0h_formal_regis1_scannet200_k5_aioff_20260819", 0),
                   "s0hon": ("s0hon_formal_regis1_scannet200_k5_20260819", 1),
                   "s0g": ("s0g_formal_regis4_scannet200_k5_20260819", 2)}
    for arm,(rid,g) in running_now.items():
        if (not is_done(rid)) and (any_proc(rid) or all_logs(rid)):
            gpu_cells[g] = rid
    print("seeded:", gpu_cells, flush=True)
    queue = list(QUEUE)
    launched = set()
    failed = set()
    started = time.time()

    while queue:
        time.sleep(90)
        progressed = False
        for g in (0, 1, 2):
            cur = gpu_cells[g]
            if cur is not None and is_done(cur):
                print("[free %s] %s done" % (g, cur), flush=True)
                gpu_cells[g] = None
            if cur is not None and stale(cur):
                print("[free %s] %s stale/dead -> skip" % (g, cur), flush=True)
                failed.add(cur)
                gpu_cells[g] = None
            if gpu_cells[g] is None and queue:
                arm, r = queue.pop(0)
                if (arm, r) in launched:
                    continue
                launched.add((arm, r))
                rid = runid(arm, r)
                if is_done(rid):
                    print("[skip] %s already done" % rid, flush=True)
                    gpu_cells[g] = None
                    continue
                print("[launch] %s -> gpu %s (queue-left=%d)" % (rid, g, len(queue)), flush=True)
                r = subprocess.run(["bash", LDR, arm, str(r), str(g)], capture_output=True, text=True)
                print("  rc=%s %s" % (r.returncode, r.stdout.strip()[:200]), flush=True)
                gpu_cells[g] = rid
                progressed = True
        # persist manifest
        json.dump({"started_at": started, "gpu_cells": gpu_cells,
                   "queue_left": queue, "launched": sorted(launched),
                   "failed": sorted(failed)},
                  open(MAN, "w"), indent=1)
        if not progressed and all((gpu_cells[g] is None) for g in gpu_cells) and queue:
            print("no progress; sleeping", flush=True)
    print("mega-schedule complete; all queued cells handled", flush=True)

if __name__ == "__main__":
    main()