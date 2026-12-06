#!/usr/bin/env python3
"""Generate A2 class weights from v2c packages, in BOTH label spaces.

Fixes the label-space bug found in round-0: gen_weight_correct.py emitted
INTERLEAVED-space weights while the trainer indexes class_weight by
BASEFIRST new_target ids.  We count exposure from the v2c npz directly
(basefirst -> BF2BN -> interleaved), apply the registered formula
(w = 1/sqrt(exposure), exposure = anchors + 5000 patch, mean-normalize over
45 novel classes, clip [0.5, 3], Base = 1), and emit the BASEFIRST dict for
the config plus an INTERLEAVED copy for audit.
"""
import glob, json, sys
import numpy as np

sys.path.insert(0, "/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4")
from gfs_class_space_v4 import GFS57_INTERLEAVED, BF2BN, NUM_BASE  # noqa: E402

BASE = "/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4"
PKG = {"2": f"{BASE}/f2_anchor_isb_regis2_v2c",
       "4": f"{BASE}/f2_anchor_isb_regis4_v2c",
       "5": f"{BASE}/f2_anchor_isb_regis5_v2c"}
BASE_BN = {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}
CB13 = ["shower curtain", "kitchen counter", "shower wall", "bag", "book",
        "clothes", "jacket", "mirror", "telephone", "recycling bin",
        "bathroom vanity", "paper towel dispenser", "office chair"]


def weights_for(reg: str):
    cnt_arr = np.zeros(57, dtype=np.int64)   # basefirst-space anchor counts from npz
    for f in glob.glob(PKG[reg] + "/scene*.npz"):
        a = np.load(f)["anchor"]
        am = a >= NUM_BASE
        if am.any():
            cnt_arr += np.bincount(BF2BN[a[am].astype(np.int64)], minlength=57)
    # exposure in interleaved space
    w_bn = np.ones(57, dtype=np.float32)
    novel_raw = []
    for cid in range(57):
        if cid in BASE_BN:
            continue
        exp = max(int(cnt_arr[cid]) + 5000, 1)
        w_bn[cid] = 1.0 / np.sqrt(exp)
        novel_raw.append(w_bn[cid])
    mean_novel = float(np.mean(novel_raw))
    for cid in range(57):
        if cid not in BASE_BN:
            w_bn[cid] = w_bn[cid] / mean_novel
    w_bn = np.clip(w_bn, 0.5, 3.0)
    for cid in BASE_BN:
        w_bn[cid] = 1.0
    # convert to basefirst space: w_bf[b] = w_bn[BF2BN[b]]
    w_bf = w_bn[BF2BN].astype(np.float32)
    for b in range(NUM_BASE):          # basefirst base block -> 1.0
        w_bf[b] = 1.0
    print(f"regis{reg}: anchor_total={int(cnt_arr.sum())} mean_novel_raw={mean_novel:.5f} "
          f"bf[min={w_bf.min():.3f} max={w_bf.max():.3f}]")
    for n in CB13:
        bn = GFS57_INTERLEAVED.index(n)
        bf = int(np.flatnonzero(BF2BN == bn)[0])
        print(f"  {n:24s} anchors={int(cnt_arr[bn]):>7d}  w_bn={w_bn[bn]:.3f}  w_bf={w_bf[bf]:.3f}")
    return w_bf, w_bn, cnt_arr


if __name__ == "__main__":
    out = {}
    for reg in ("2", "4", "5"):
        w_bf, w_bn, cnt = weights_for(reg)
        json.dump({str(i): float(v) for i, v in enumerate(w_bf)},
                  open(f"/tmp/class_weight_v2c_bf_regis{reg}.json", "w"), indent=1)
        json.dump({str(i): float(v) for i, v in enumerate(w_bn)},
                  open(f"/tmp/class_weight_v2c_bn_regis{reg}.json", "w"), indent=1)
        out[f"regis{reg}"] = {"counts_bn": {str(k): int(v) for k, v in enumerate(cnt) if v > 0}}
    json.dump(out, open("/tmp/v2c_anchor_counts.json", "w"))
    print("WEIGHTS DONE")
