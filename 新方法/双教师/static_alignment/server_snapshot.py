#!/usr/bin/env python3
"""Server-side long-wait snapshotter (55-min cadence). Sleeps ~3300s per cycle,
then snapshots the baseline cells + mega scheduler + GPU into a JSON so any
short client poll can observe ~1h-scale progress without exceeding host caps.
"""
import os, time, json, subprocess, glob

ROOT = "/duqifei/duqifei/fewshot"
OUT = "/chencen005/users/duqifei/baseline_snapshot.json"
FAMS = ["s0g_baseline", "s0h_baseline"]
INTERVAL = 3300

def cell_last(fam, r):
    d = "%s/logs/%s_regis%d_20260820" % (ROOT, fam, r)
    if not os.path.isdir(d):
        return {"exists": False}
    outs = sorted(glob.glob(os.path.join(d, "*_20260820.train*.out")))
    if not outs:
        return {"exists": True, "logs": 0}
    txt = open(outs[-1], encoding="utf-8", errors="ignore").read()
    lines = txt.splitlines()
    final = "Eval result: Final" in txt
    last = lines[-1][:180] if lines else ""
    return {"exists": True, "final": final, "last": last, "log": os.path.basename(outs[-1])}

def snapshot():
    cells = {}
    for fam in FAMS:
        for r in range(1, 6):
            cells["%s_regis%d" % (fam, r)] = cell_last(fam, r)
    mega_txt = ""
    mp = "/tmp/mega_baseline.log"
    if os.path.isfile(mp):
        mega_txt = open(mp, encoding="utf-8", errors="ignore").read()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()[:3]
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "cells": cells, "mega_tail": mega_txt[-800:], "gpu": gpu}
    json.dump(rec, open(OUT, "w"), indent=1)
    # also write a tiny human-readable line
    with open("/tmp/baseline_snapshot.txt", "w") as f:
        for name, c in cells.items():
            f.write("%s final=%s %s\n" % (name, c.get("final"), c.get("last", "")))
        f.write("mega: " + mega_txt.splitlines()[-1][:120] + "\n")
        f.write("gpu: " + " | ".join(gpu) + "\n")
    return rec

if __name__ == "__main__":
    print("snapshotter started; interval", INTERVAL, flush=True)
    while True:
        time.sleep(INTERVAL)
        try:
            snapshot()
            print("snapshotted", flush=True)
        except Exception as e:
            print("snapshot err", e, flush=True)