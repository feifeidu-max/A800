"""Absolute anchor statistics for the deployed v2c anchor banks.

Gives the denominators reviewers asked for behind the loss-allocation table:
total training points, anchor counts, long-tail (scarcity-weighted) anchor
counts, and high-noise class anchor counts.
"""
import ast
import glob
import json
import os
import re

import numpy as np

ROOT = "/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4"
CFG = "/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2/cfg_regis1.py"
H = [12, 14, 15, 16, 17, 21, 23, 25, 26, 27, 29, 33, 34, 36, 37, 39, 46, 50, 53, 54, 55, 56]

src = open(CFG).read()
m = re.search(r"class_weight = dict\((\{.*?\})\)", src, re.S)
cw = {int(k): float(v) for k, v in ast.literal_eval(m.group(1)).items()}
longtail = sorted([c for c, v in cw.items() if c >= 12 and v >= 1.5])
print("n_classes", len(cw), "n_longtail(w>=1.5)", len(longtail), longtail)
print("max_weight", max(cw.values()), "min_novel_weight", min(v for c, v in cw.items() if c >= 12))

out = {}
for reg in ("1", "2", "3", "4", "5"):
    d = f"{ROOT}/f2_anchor_isb_regis{reg}_v2c"
    files = sorted(glob.glob(os.path.join(d, "scene*.npz")))
    cnt = np.zeros(57, dtype=np.int64)
    n_points = 0
    for f in files:
        a = np.load(f)["anchor"]
        n_points += int(a.size)
        v = a[a >= 0]
        if v.size:
            cnt += np.bincount(v.astype(np.int64), minlength=57)[:57]
    tot = int(cnt.sum())
    lt = int(cnt[longtail].sum())
    hn = int(cnt[H].sum())
    out[reg] = {"n_scenes": len(files), "n_points": n_points, "anchors": tot,
                "anchor_share_pct": round(100 * tot / n_points, 2),
                "longtail_anchors": lt, "longtail_share_pct": round(100 * lt / tot, 2),
                "longtail_points_pct": round(100 * lt / n_points, 2),
                "highnoise_anchors": hn, "highnoise_share_pct": round(100 * hn / tot, 2),
                "per_class": cnt.tolist()}
    print(f"regis{reg}: points={n_points:,} anchors={tot:,} ({out[reg]['anchor_share_pct']}%) "
          f"longtail={lt:,} ({out[reg]['longtail_share_pct']}% of anchors) "
          f"highnoise={hn:,} ({out[reg]['highnoise_share_pct']}%)", flush=True)

json.dump(out, open("/duqifei/duqifei/chk_pdcat/anchor_stats_v2c.json", "w"), indent=1)
print("saved")
