import re
for r in (1, 2):
    rid = ("s0g_formal_regis%d_scannet200_k5%s_20260819" % (r, "_aioff" if r == 1 else "")).replace("_aioff", "") if False else None
    p = "/duqifei/duqifei/fewshot/logs/s0g_formal_regis%d_scannet200_k5_20260819/s0g_formal_regis%d_scannet200_k5_20260819.train.out" % (r, r)
    if r == 1:
        p = "/duqifei/duqifei/fewshot/logs/s0g_formal_regis1_scannet200_k5_aioff_20260819/s0g_formal_regis1_scannet200_k5_aioff_20260819.train.out"
    t = open(p, encoding="utf-8", errors="ignore").read()
    for l in t.splitlines():
        if "Eval result: Final" in l:
            print("%s: %s" % (r, l[l.find("Eval"):l.find("Eval")+190]))