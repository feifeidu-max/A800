import os
p="/duqifei/duqifei/fewshot/logs/s0g_formal_regis1_scannet200_k5_aioff_20260819/s0g_formal_regis1_scannet200_k5_aioff_20260819.train.out"
txt=open(p,encoding="utf-8",errors="ignore").read()
print("len", len(txt))
print("has 'Eval result: Final':", "Eval result: Final" in txt)
print("has 'Val result':", "Val result" in txt)
for l in txt.splitlines():
    if "Final" in l:
        print("FINAL LINE:", l[:200])
print("last:", txt.splitlines()[-1][:160])