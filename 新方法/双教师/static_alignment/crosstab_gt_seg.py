import numpy as np
from collections import Counter

VAL = "/datasets/public/ScanNet200/val"
EV = "/chencen005/users/duqifei/regionplc_val_evidence/v8"
sc = "scene0011_00"
d = np.load(EV + "/%s.npz" % sc)
pi = d["point_index"].astype(np.int64)
gt = d["gt"].astype(np.int64)
seg = np.load(VAL + "/%s/segment200.npy" % sc).astype(np.int64)
m = gt >= 0
pairs = Counter(zip(seg[pi[m]].tolist(), gt[m].tolist()))
print("cross-tab (seg_pos -> gt): most common pairs")
for (sp, g), c in pairs.most_common(40):
    print("  seg_pos=%3d -> gt=%3d  count=%8d" % (sp, g, c))
# per-seg mode
print("\nper seg_pos mode gt:")
byseg = {}
for (sp, g), c in pairs.items():
    byseg.setdefault(sp, Counter())[g] += c
for sp in sorted(byseg):
    g, c = byseg[sp].most_common(1)[0]
    tot = sum(byseg[sp].values())
    print("  seg_pos=%3d -> mode gt=%3d (frac %.3f, n=%d)" % (sp, g, c / tot, tot))