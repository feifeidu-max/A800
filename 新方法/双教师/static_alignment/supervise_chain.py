#!/usr/bin/env python3
"""
Auto-chain supervisor v2 (S0-G style): wait for an already-running regis1
(run_id given), then auto-launch regis2..5 via run_formal_cell_generic.sh on the
same GPU, chaining each on completion. Enables unattended regis1-5 for the
plan's paired statistics (§11.3).
"""
import os, subprocess, time, sys

ROOT = "/duqifei/duqifei/fewshot"

def log_path(run_id):
    return "%s/logs/%s/%s.train.out" % (ROOT, run_id, run_id)

def is_done(run_id):
    # check both canonical log and any resume logs (train_resume*.out)
    for suffix in ("", ".train_resume1", ".train_resume2"):
        p = "%s/logs/%s/%s%s.out" % (ROOT, run_id, run_id, suffix)
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="ignore") as f:
                if "Eval result: Final" in f.read():
                    return True
    return False

def wait_done(run_id, poll):
    while True:
        if is_done(run_id):
            print("[%s] done (Final present)" % run_id, flush=True)
            return True
        p = log_path(run_id)
        found = False
        for suffix in ("", ".train_resume1"):
            q = p.replace(".train.out", suffix + ".out")
            if os.path.isfile(q) and os.path.getmtime(q) < time.time() - 1200:
                found = found or True
        if found:
            print("[%s] log old without Final -> stop chain" % run_id, flush=True)
            return False
        time.sleep(poll)

def main():
    arm = sys.argv[1]          # e.g. s0g
    gpu = sys.argv[2]          # 0-2
    first_run_id = sys.argv[3] # currently-running regis1 run_id to wait on
    first_regis = int(sys.argv[4]) if len(sys.argv) > 4 else 2  # next regis to launch
    last_regis = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    poll = int(sys.argv[6]) if len(sys.argv) > 6 else 120
    print("supervisor arm=%s gpu=%s first=%s launch regis %d..%d" % (arm, gpu, first_run_id, first_regis, last_regis), flush=True)
    ok = wait_done(first_run_id, poll)
    if not ok:
        print("first run not ok; chain aborted", flush=True)
        return
    for r in range(first_regis, last_regis + 1):
        run_id = "%s_formal_regis%d_scannet200_k5_20260819" % (arm, r)
        print("[chain] launch %s (gpu=%s)" % (run_id, gpu), flush=True)
        subprocess.run(["bash", "/tmp/run_formal_cell_generic.sh", arm, str(r), gpu])
        time.sleep(poll)
        if not wait_done(run_id, poll):
            print("chain stopped at %s" % run_id, flush=True)
            return
    print("supervisor complete", flush=True)

if __name__ == "__main__":
    main()