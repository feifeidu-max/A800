import os
logs = {
 "S0-H": "/duqifei/duqifei/fewshot/logs/s0h_formal_regis1_scannet200_k5_aioff_20260819/s0h_formal_regis1_scannet200_k5_aioff_20260819.train.out",
 "S0-H-on": "/duqifei/duqifei/fewshot/logs/s0hon_formal_regis1_scannet200_k5_20260819/s0hon_formal_regis1_scannet200_k5_20260819.train.out",
 "S0-G": "/duqifei/duqifei/fewshot/logs/s0g_formal_regis1_scannet200_k5_aioff_20260819/s0g_formal_regis1_scannet200_k5_aioff_20260819.train.out",
}
for name, p in logs.items():
    txt = open(p, encoding="utf-8", errors="ignore").read()
    oom = txt.count("OutOfMemoryError") + txt.count("out of memory")
    trc = txt.count("Traceback")
    lines = txt.splitlines()
    last = lines[-1][:170] if lines else "?"
    print("%s  OOM=%d Traceback=%d  last=%s" % (name, oom, trc, last))