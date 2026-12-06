#!/usr/bin/env python3
"""Local bounded waiter: polls the S0-H smoke on a800 until the run's done status
or an 'Eval result: Final' appears in the train log. Cap ~50 min surfacing state."""
import subprocess, time, sys

TAG = "s0h_phase2_bs2_scannet200_k5_regis1_aioff_smoke_20260819"
LOG = ("/duqifei/duqifei/fewshot/logs/%s/%s.train.out" % (TAG, TAG))
DONE = ("/duqifei/duqifei/fewshot/logs/%s/done_%s.status" % (TAG, TAG))
CAP = 3000  # seconds
start = time.monotonic()

def sh(cmd):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
        return r.stdout
    except Exception:
        return ""

while time.monotonic() - start < CAP:
    out = sh('ssh -o ConnectTimeout=40 -o BatchMode=yes a800 "tail -200 %s | grep -E \\"Eval result|Final|mIoU\\" | tail -6; echo __DONE__; cat %s 2>/dev/null" 2>/dev/null' % (LOG, DONE))
    print("[%.0fs] %s" % (time.monotonic() - start, out.replace("\n", " | ")[:800]), flush=True)
    if "__DONE__" in out:
        done = out.split("__DONE__")[-1].strip()
        print("DONE status:", done, flush=True)
        if done not in ("", "1"):
            break
    time.sleep(60)
print("waiter cap reached or completed", flush=True)
