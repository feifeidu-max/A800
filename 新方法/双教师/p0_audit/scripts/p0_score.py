#!/usr/bin/env python3
import torch, numpy as np, json, sys
ICAT = json.load(open("/tmp/p0_icat.json"))
NAME2SEM = json.load(open("/tmp/p0_name2sem.json"))
d = torch.load(sys.argv[1], map_location="cpu")
gt = torch.load(sys.argv[2], map_location="cpu")
sem_o = np.asarray(gt[2]); N = sem_o.shape[0]
def rle_decode(rle):
    length = rle["length"]; s = rle["counts"]
    if isinstance(s, str): s = s.split()
    s = np.asarray(s, dtype=np.int32)
    starts, nums = s[0::2]-1, s[1::2]; ends = starts+nums
    mask = np.zeros(length, dtype=np.uint8)
    for lo, hi in zip(starts, ends): mask[lo:hi]=1
    return mask
masks = d["ins"]; cats = d["final_class"].tolist(); confs = d["conf"].tolist()
cf = np.full(N, -1.0); pred = np.full(N, -1, dtype=np.int32)
per_fc_correct = {}
per_fc_tot = {}
for k in range(len(masks)):
    m = masks[k]
    mask = rle_decode(m) if isinstance(m, dict) else (m==1).numpy().astype(np.uint8)
    idx = np.flatnonzero(mask)
    better = confs[k] > cf[idx]
    fc = cats[k]
    sem = NAME2SEM.get(ICAT[fc])
    if sem is None:
        sem = -2
    act = idx[better]
    pred[act] = sem
    cf[act] = confs[k]
    corr = sem == sem_o[act]
    per_fc_correct[fc] = per_fc_correct.get(fc, 0) + int(np.count_nonzero(corr))
    per_fc_tot[fc] = per_fc_tot.get(fc, 0) + len(act)
cov = np.count_nonzero(cf >= 0)
denom = np.count_nonzero((sem_o > 0) & (pred >= 0))
ok = np.count_nonzero((sem_o > 0) & (pred == sem_o) & (pred >= 0))
print("covered:", cov, "/", N, "cov_frac:", round(cov/N, 4))
print("acc on GT-positive covered:", round(ok/max(denom,1), 4), "(", ok, "/", denom, ")")
# per-class accuracy for classes with support
rows = []
for fc in per_fc_tot:
    t = per_fc_tot[fc]
    if t >= 500:
        rows.append((fc, ICAT[fc], round(per_fc_correct[fc]/t, 3), t))
rows.sort()
for fc, nm, acc, t in rows:
    print(f"fc {fc:4d} {nm:28s} acc {acc:.3f} pts {t}")
