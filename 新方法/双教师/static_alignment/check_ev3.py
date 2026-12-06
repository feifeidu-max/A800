import numpy as np
for v in ["gsam", "isb"]:
    p = "/chencen005/users/duqifei/open3dis_cache/point_evidence_v3/%s/scene0011_00.npz" % v
    d = np.load(p)
    print(v, "keys", list(d.keys()), "N", len(d["top1"]),
          "valid", int(d["valid"].sum()),
          "uniq_top1", sorted(set(d["top1"].tolist()))[:14],
          "conf", (float(d["conf"].min()), float(d["conf"].max())))