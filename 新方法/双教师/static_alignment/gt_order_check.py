import numpy as np

RPL = "/chencen005/users/duqifei/regionplc_val_evidence/v1"
sc = "scene0011_00"
r = np.load("%s/%s.npz" % (RPL, sc))
gt = r["gt"].astype(np.int64)
uniq, cnt = np.unique(gt, return_counts=True)
order = np.argsort(-cnt)
print("gt unique values (counts):")
for u, c in sorted(zip(uniq.tolist(), cnt.tolist()), key=lambda x: -x[1])[:40]:
    print("   gt = %3d  count %8d" % (u, c))

# The fork's two candidate orderings:
BASENOVEL = ["floor","wall","door","chair","window","trash can","table","ceiling","doorframe",
"cabinet","object","shelf","desk","sink","picture","backpack","couch","box","pillow","bed",
"radiator","mirror","whiteboard","lamp","curtain","toilet","book","monitor","bookshelf","towel",
"tv","clothes","coffee table","office chair","nightstand","bag","dresser","toilet paper",
"recycling bin","kitchen cabinet","refrigerator","bathtub","telephone","plant","stool","keyboard",
"shoe","jacket","shower curtain","armchair","microwave","computer tower","bathroom vanity",
"kitchen counter","shower wall","paper towel dispenser","file cabinet"]
BASE = ["refrigerator","desk","curtain","bookshelf","bed","table","window","cabinet","door","chair","floor","wall"]
novel = [x for x in BASENOVEL if x not in BASE]
BASEFIRST = BASE + novel
print("\nBASENOVEL order: index 3=%s, 9=%s, 10=%s, 11=%s" % (BASENOVEL[3], BASENOVEL[9], BASENOVEL[10], BASENOVEL[11]))
print("BASEFIRST order: index 9=%s, 10=%s, 11=%s, 12=%s" % (BASEFIRST[9], BASEFIRST[10], BASEFIRST[11], BASEFIRST[12]))
# Which classes are most frequent in gt (by each order)?
print("\nIf gt were BASENOVEL-order, top classes would be:", [BASENOVEL[u] for u, c in sorted(zip(uniq.tolist(), cnt.tolist()), key=lambda x: -x[1])[:12]])
print("If gt were BASEFIRST-order, top classes would be:", [BASEFIRST[u] for u, c in sorted(zip(uniq.tolist(), cnt.tolist()), key=lambda x: -x[1])[:12]])
# Compare with seg file
seg = np.load("/datasets/public/ScanNet200/val/%s/segment200.npy" % sc).astype(np.int64)
pi = r["point_index"].astype(np.int64)
from collections import Counter
seg_at = seg[pi]
print("\nseg at point_index: uniq", sorted(set(seg_at.tolist())))
# For seg positions, the name is CLASS_LABELS_200[pos]; verify one: seg 0 = wall
print("sample: gt[0:8]=", gt[:8].tolist(), " seg[pi][0:8]=", seg_at[:8].tolist())