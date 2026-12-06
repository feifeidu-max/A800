import re
p="/duqifei/duqifei/fewshot/logs/s0g_formal_regis1_scannet200_k5_aioff_20260819/s0g_formal_regis1_scannet200_k5_aioff_20260819.train.out"
txt=open(p,encoding="utf-8",errors="ignore").read()
for l in txt.splitlines():
    if "Eval result: Final" in l:
        print(l[:260])
# print last 400 chars before class detail to see aggregate lines
idx=0
for i,l in enumerate(txt.splitlines()):
    if "Val result" in l or "Eval result" in l:
        print("AGG:", i, l[:260])