import re, os
files = {
 "S0-H-on": "/duqifei/duqifei/fewshot/logs/s0hon_phase2_bs2_scannet200_k5_regis1_smoke_20260819/s0hon_phase2_bs2_scannet200_k5_regis1_smoke_20260819.train.out",
 "S0-G-v2": "/duqifei/duqifei/fewshot/logs/s0g_v2_phase2_k5_scannet200_regis1_aioff_smoke_20260819/s0g_v2_phase2_k5_scannet200_regis1_aioff_smoke_20260819.train.out",
}
for name, path in files.items():
    print("=====", name, "=====")
    if not os.path.isfile(path):
        print("NO LOG"); continue
    txt = open(path, encoding="utf-8", errors="ignore").read()
    for pat in ["Eval result: Final mIoU", "Eval result: Final mPrecision", "Eval result: Final mRecall",
                "Val result: mIoU", "error", "Error", "Traceback", "out of memory"]:
        hits = [l for l in txt.splitlines() if pat in l]
        for h in hits[-3:]:
            print("  ", h[:260])
    # is process still running?
    print("  (lastline)", txt.splitlines()[-1][:200])
