import numpy as np

RPL = "/chencen005/users/duqifei/regionplc_val_evidence/v1"
sc = "scene0011_00"
r = np.load("%s/%s.npz" % (RPL, sc))
gt = r["gt"].astype(np.int64)
raw = r["raw_pred"].astype(np.int64)
ps = r["ps_pred"].astype(np.int64)
pi = r["point_index"].astype(np.int64)
known = gt >= 0
print("raw vs gt  (known):", float((raw[known] == gt[known]).mean()), "on", int(known.sum()))
print("raw vs gt  (raw>=0):", float((raw[raw >= 0] == gt[raw >= 0]).mean()), "on", int((raw >= 0).sum()))
print("ps  vs gt  (ps >=0):", float((ps[ps >= 0] == gt[ps >= 0]).mean()), "on", int((ps >= 0).sum()))
print("ps  vs raw (both>=0):", float((ps[ps >= 0] == raw[ps >= 0]).mean()))

# Consistency: is gt a REMAPPING of raw? e.g., gt == base-first remap of raw?
# base-first index: chair=9, floor=10, wall=11; novel start at 12
BASE = ["refrigerator","desk","curtain","bookshelf","bed","table","window","cabinet","door","chair","floor","wall"]
BASENOVEL = ["floor","wall","door","chair","window","trash can","table","ceiling","doorframe",
"cabinet","object","shelf","desk","sink","picture","backpack","couch","box","pillow","bed",
"radiator","mirror","whiteboard","lamp","curtain","toilet","book","monitor","bookshelf","towel",
"tv","clothes","coffee table","office chair","nightstand","bag","dresser","toilet paper",
"recycling bin","kitchen cabinet","refrigerator","bathtub","telephone","plant","stool","keyboard",
"shoe","jacket","shower curtain","armchair","microwave","computer tower","bathroom vanity",
"kitchen counter","shower wall","paper towel dispenser","file cabinet"]
novel = [x for x in BASENOVEL if x not in BASE]
BASEFIRST = BASE + novel  # 57
def remap_basefirst_to_basenovel(arr):
    out = np.full(arr.shape, -1, dtype=np.int64)
    for i, name in enumerate(BASEFIRST):
        j = BASENOVEL.index(name)
        out[arr == i] = j
    return out
gt_bf2bn = remap_basefirst_to_basenovel(gt)
print("gt remapped basefirst->basenovel matches raw:", float((raw[known] == gt_bf2bn[known]).mean()))