#!/usr/bin/env python3
"""One-call live status for all dual-teacher/HOP3D cells + supervisors + results."""
import os, re, json, subprocess

ROOT="/duqifei/duqifei/fewshot"
ARMS={"s0h":("S0-H","HOP3D/off"),"s0hon":("S0-H-on","HOP3D/on"),"s0g":("S0-G","GFSVL/off")}
def runid(arm,r):
    if r==1 and arm in("s0g","s0h"):
        return "%s_formal_regis1_scannet200_k5_aioff_20260819" % arm
    if r==1 and arm=="s0hon":
        return "s0hon_formal_regis1_scannet200_k5_20260819"
    return "%s_formal_regis%d_scannet200_k5_20260819"%(arm,r)
def latest_log(rid):
    base="%s/logs/%s"%(ROOT,rid)
    if not os.path.isdir(base): return None
    outs=[os.path.join(base,f) for f in os.listdir(base) if f.startswith(rid+".train") and f.endswith(".out")]
    return max(outs,key=os.path.getmtime) if outs else None
def tail(p,n=1,ln=150):
    t=open(p,encoding="utf-8",errors="ignore").read().splitlines()
    # prefer the last Train line
    tr=[l for l in t if "Train:" in l]
    src = tr[-1] if tr else (t[-1] if t else "")
    return src[:ln]
def step_eat(line):
    m=re.search(r"Train: \[(\d+)/(\d+)\]\[(\d+)/(\d+)\](?:.*?Remain ([\d:]+))?",line)
    if m: return "%s/%s ep %s/%s eat %s"%(m.group(3),m.group(4),m.group(1),m.group(2),m.group(5) or "-")
    return line[:60]
print("== cells ==")
for arm,(a,d) in ARMS.items():
    lines=[]
    for r in range(1,6):
        rid=runid(arm,r); lg=latest_log(rid)
        if lg is None: lines.append("r%s:-" % r); continue
        txt=open(lg,encoding="utf-8",errors="ignore").read()
        if "Eval result: Final" in txt:
            m=re.search(r"H[M]{1,2}Io_U?:\s*([\d.]+)",txt) or re.search(r"HM_IoU:\s*([\d.]+)",txt)
            hm_= m.group(1) if m else "?"
            # refine: find mIoU & HM
            mm=re.search(r"Eval result: Final mIoU: ([\d.]+),.*?HM_?Io?U: ([\d.]+)",txt)
            lines.append("r%s:FINAL(mIoU=%s,HM=%s)"%(r, mm.group(1) if mm else "?", mm.group(2) if mm else "?"))
        else:
            lines.append("r%s:%s"%(r, step_eat(tail(lg))))
    print("%-7s %-10s: %s"%(arm,a," | ".join(lines)))
print("== supervisors ==")
ps=subprocess.run(["ps","-eo","pid=,args="],capture_output=True,text=True).stdout
n=sum(1 for ln in ps.splitlines() if "supervise_chain" in ln)
print("supervisor_count=",n)
try:
    d=json.load(open("/chencen005/users/duqifei/results_regis.json"))
    print("results_table_rows=", {arm: [ (1 if d.get(arm,{}).get(str(r),{}).get("has_final") else 0) for r in range(1,6)] for arm in ARMS})
except Exception as e:
    print("results none", e)