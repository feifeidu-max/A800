import numpy as np

RPL = "/chencen005/users/duqifei/regionplc_val_evidence/v1"
EV3 = "/chencen005/users/duqifei/open3dis_cache/point_evidence_v3"

sc = "scene0011_00"
r = np.load("%s/%s.npz" % (RPL, sc))
o = np.load("%s/gsam/%s.npz" % (EV3, sc))
N_full = len(o["top1"])
pi = r["point_index"].astype(np.int64)
print("point_index: min", pi.min(), "max", pi.max(), "N", len(pi), "full-cloud N", N_full)
print("point_index unique?", len(np.unique(pi)) == len(pi))
gt = r["gt"]; ps = r["ps_pred"]; ai = r["orig_ai"]
known = gt >= 0
pt = pi[known]
gt_k = gt[known]
b = o["top1"][pt]; bv = o["valid"][pt]
b = b.astype(np.int64); b[~bv] = -1
N_known = known.sum()
print("known pts", N_known, "B valid on joined pts", int((b >= 0).sum()),
      "cov", round((b >= 0).mean(), 4))
m = b >= 0
print("B acc all-known:", round((m & (b == gt_k)).sum() / max(m.sum(), 1), 4), "on", int(m.sum()), "valid pts")
# also raw full-cloud B acc for comparison
ofull = o["top1"].astype(np.int64); ofull[~o["valid"]] = -1
seg_full = np.full(N_full, -1, dtype=np.int64)
# need GT at full cloud: not stored here; use probe5 style via seg file
import os
seg = np.load("/datasets/public/ScanNet200/val/%s/segment200.npy" % sc).astype(np.int64)
GFS = ["floor","wall","door","chair","window","trash can","table","ceiling","doorframe","cabinet",
"object","shelf","desk","sink","picture","backpack","couch","box","pillow","bed","radiator",
"mirror","whiteboard","lamp","curtain","toilet","book","monitor","bookshelf","towel","tv","clothes",
"coffee table","office chair","nightstand","bag","dresser","toilet paper","recycling bin",
"kitchen cabinet","refrigerator","bathtub","telephone","plant","stool","keyboard","shoe","jacket",
"shower curtain","armchair","microwave","computer tower","bathroom vanity","kitchen counter",
"shower wall","paper towel dispenser","file cabinet"]
name2g = {n: i for i, n in enumerate(GFS)}
vals = sorted(set(seg.tolist()))
print("unique seg values", vals[:20], "... total", len(vals))
# check seg value interpretation: is seg (position) -> name -> gfs? print mapping for a few
for v in vals[:10]:
    print("  seg", v, "->", "??")
# join sanity: compare regionplc point's gt with seg value at that vertex
seg_g = np.full(N_full, -1, dtype=np.int64)
for pos in range(200):
    pass  # need CLASS_LABELS_200; skip