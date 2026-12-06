#!/usr/bin/env python3
"""
Collect per-regis terminal results for plan arms into a persistent JSON table:
  results_regis.json  { arm: { regis: {mIoU, Base, Novel, HM, has_final} } }
Scans both canonical and resume logs. Run each round; fills incrementally.
"""
import os, re, json, sys

ROOT = "/duqifei/duqifei/fewshot"
ARMS = ["s0h", "s0hon", "s0g"]
OUT = "/chencen005/users/duqifei/results_regis.json"

def runid(arm, r):
    # S0-G/S0-H regis1 names carry 'aioff'; others generic. Determine by arm table:
    if r == 1 and arm == "s0g":
        return "s0g_formal_regis1_scannet200_k5_aioff_20260819"
    if r == 1 and arm == "s0h":
        return "s0h_formal_regis1_scannet200_k5_aioff_20260819"
    if r == 1 and arm == "s0hon":
        return "s0hon_formal_regis1_scannet200_k5_20260819"
    return "%s_formal_regis%d_scannet200_k5_20260819" % (arm, r)

def find_log(run_id):
    base = "%s/logs/%s" % (ROOT, run_id)
    cands = [os.path.join(base, run_id + ".train.out")]
    if os.path.isdir(base):
        for f in sorted(os.listdir(base)):
            if f.startswith(run_id + ".train") and f.endswith(".out"):
                cands.append(os.path.join(base, f))
    for c in cands:
        if os.path.isfile(c):
            return c
    return None

def parse_final(txt):
    m = re.search(r"Eval result: Final\s+mIoU:\s*([\d.]+),\s*BASE(?:_IoU)?:\s*([\d.]+),\s*NOVEL(?:_IoU)?:\s*([\d.]+),\s*(?:hm_mIoU|HM_IoU|HM):\s*([\d.]+)", txt)
    if m:
        return {"mIoU": float(m.group(1)), "Base": float(m.group(2)), "Novel": float(m.group(3)), "HM": float(m.group(4)), "has_final": True}
    return None

res = {}
for arm in ARMS:
    res[arm] = {}
    for r in range(1, 6):
        rid = runid(arm, r)
        log = find_log(rid)
        got = {"run_id": rid, "log": log}
        if log:
            txt = open(log, encoding="utf-8", errors="ignore").read()
            f = parse_final(txt)
            if f:
                got.update(f)
                got["has_final"] = True
            else:
                got["has_final"] = False
        else:
            got["has_final"] = False
        res[arm][str(r)] = got
json.dump(res, open(OUT, "w"), indent=1)
# print summary
for arm in ARMS:
    line = [arm]
    for r in range(1, 6):
        e = res[arm][str(r)]
        line.append("%s=%s" % ("regis%d" % r, round(e["HM"], 4) if e.get("has_final") else "-"))
    print("  ".join(line))