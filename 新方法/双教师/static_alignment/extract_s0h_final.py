import re, glob, os
L = "/duqifei/duqifei/fewshot/logs/s0h_phase2_bs2_scannet200_k5_regis1_aioff_smoke_20260819/s0h_phase2_bs2_scannet200_k5_regis1_aioff_smoke_20260819.train.out"
done = "/duqifei/duqifei/fewshot/logs/s0h_phase2_bs2_scannet200_k5_regis1_aioff_smoke_20260819/done_s0h_phase2_bs2_scannet200_k5_regis1_aioff_smoke_20260819.status"
txt = open(L, encoding="utf-8", errors="ignore").read()
lines = txt.splitlines()
print("log lines:", len(lines))
for kw in ("Eval result: Final", "Final", "mean IoU", "mIoU", "Error", "Traceback", "out of memory"):
    idx = [i for i, l in enumerate(lines) if kw.lower() in l.lower()]
    for i in idx[-4:]:
        print("HIT", kw, "=>", lines[i][:300])
print("tail:")
for l in lines[-8:]:
    print(l[:260])
print("done status:", open(done).read().strip() if os.path.isfile(done) else "NO_DONE")
