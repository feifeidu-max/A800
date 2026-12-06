#!/usr/bin/env python3
import json, os, subprocess, datetime

CELLS = [
 {"arm":"S0-H","variant":"hop3d","ai":"off","budget":"80ep/regis1","run_id":"s0h_formal_regis1_scannet200_k5_aioff_20260819","gpu":0,"config":"HOP3D/configs/scannet200/s0h_formal_regis1_scannet200_k5_aioff_20260819.py","repo":"HOP3D","launched_at":"2026-08-19T15:16","phase1":"hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth"},
 {"arm":"S0-H-on","variant":"hop3d","ai":"on","budget":"80ep/regis1","run_id":"s0hon_formal_regis1_scannet200_k5_20260819","gpu":1,"config":"HOP3D/configs/scannet200/s0hon_formal_regis1_scannet200_k5_20260819.py","repo":"HOP3D","launched_at":"2026-08-19T15:50","phase1":"hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth"},
 {"arm":"S0-G","variant":"gfsvl","ai":"off","budget":"20ep/regis1","run_id":"s0g_formal_regis1_scannet200_k5_aioff_20260819","gpu":2,"config":"gfs-vl-official/configs/scannet200/s0g_formal_regis1_scannet200_k5_aioff_20260819.py","repo":"gfs-vl-official","launched_at":"2026-08-19T15:50","phase1":"gfs-vl-official (native 20ep budget; backbone ptv3_bk)"},
]
ROOT="/duqifei/duqifei/fewshot"
def status(c):
    log=f"{ROOT}/logs/{c['run_id']}/{c['run_id']}.train.out"
    if not os.path.isfile(log):
        return {"running":False,"last":""}
    txt=open(log,encoding="utf-8",errors="ignore").read()
    lines=txt.splitlines()
    last=lines[-1][:200] if lines else ""
    has_final = "Eval result: Final" in txt
    running = "Traceback" not in txt[-4000:] and not has_final
    epoch=None
    for m in last.split():
        if m.startswith("[") and "/" in m and m.count(":")==0 or "[" in m:
            pass
    return {"running":running,"has_final":has_final,"last":last}
reg=[]
for c in CELLS:
    s=status(c)
    reg.append({**c, **s})
json.dump(reg, open("/chencen005/users/duqifei/experiment_provenance_cells.json","w"), indent=1)
print(json.dumps(reg, indent=1, ensure_ascii=False))