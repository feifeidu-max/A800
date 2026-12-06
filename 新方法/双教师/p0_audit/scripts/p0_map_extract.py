#!/usr/bin/env python3
import torch, numpy as np, json, sys, collections, os
cache_dir = sys.argv[1]   # dir containing scene*.pth
scene_list = sys.argv[2]  # newline file of scenes
data_root = sys.argv[3]   # /datasets/public/ScanNet200/val
out_json = sys.argv[4]
scenes = [l.strip() for l in open(scene_list) if l.strip()]
fc2seg = collections.defaultdict(collections.Counter)

def rle_decode(rle):
    length = rle["length"]; s = rle["counts"]
    if isinstance(s, str): s = s.split()
    s = np.asarray(s, dtype=np.int32)
    starts, nums = s[0::2]-1, s[1::2]; ends = starts+nums
    mask = np.zeros(length, dtype=np.uint8)
    for lo, hi in zip(starts, ends): mask[lo:hi]=1
    return mask

n_ok = 0; scenes_with_issue = []
for sc in scenes:
    pth = os.path.join(cache_dir, sc + ".pth")
    segp = os.path.join(data_root, sc, "segment200.npy")
    if not (os.path.isfile(pth) and os.path.isfile(segp)):
        scenes_with_issue.append(sc); continue
    d = torch.load(pth, map_location="cpu")
    seg = np.load(segp)
    N = seg.shape[0]
    masks = d["ins"]; cats = d["final_class"].tolist(); confs = d["conf"].tolist()
    cf = np.full(N, -1.0); fcw = np.full(N, -2, dtype=np.int32)
    for k in range(len(masks)):
        m = masks[k]
        mask = rle_decode(m) if isinstance(m, dict) else (m==1).numpy().astype(np.uint8)
        if mask.shape[0] != N:
            continue
        idx = np.flatnonzero(mask)
        better = confs[k] > cf[idx]
        fcw[idx[better]] = cats[k]
        cf[idx[better]] = confs[k]
    for i in np.flatnonzero(fcw >= 0):
        fc2seg[fcw[i]][int(seg[i])] += 1
    n_ok += 1
    if n_ok % 50 == 0:
        print("processed", n_ok, flush=True)
out = {}
for fc in fc2seg:
    tot = sum(fc2seg[fc].values())
    out[int(fc)] = {"tot": int(tot), "top": sorted([(int(v), int(c)) for v, c in fc2seg[fc].items()], key=lambda x: -x[1])[:8]}
json.dump(out, open(out_json, "w"), indent=1)
print("scenes processed:", n_ok, "issues:", len(scenes_with_issue))
print("distinct fc:", len(out))
