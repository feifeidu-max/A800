#!/usr/bin/env python3
import torch, numpy as np, json, sys, os
cache_dir = sys.argv[1]
scene_list = sys.argv[2]
data_root = sys.argv[3]
out_json = sys.argv[4]
scenes = [l.strip() for l in open(scene_list) if l.strip()]
bad_len = []; no_gt = []; ok = 0; problems = {}
for sc in scenes:
    pth = os.path.join(cache_dir, sc + ".pth")
    segp = os.path.join(data_root, sc, "segment200.npy")
    if not os.path.isfile(segp):
        no_gt.append(sc); continue
    N = np.load(segp).shape[0]
    d = torch.load(pth, map_location="cpu")
    masks = d["ins"]
    lens = set()
    for m in masks:
        if isinstance(m, dict):
            lens.add(int(m["length"]))
        else:
            lens.add(int(m.shape[0]))
    if len(lens) == 1 and list(lens)[0] == N:
        ok += 1
    else:
        bad = sorted(lens)
        problems[sc] = {"N_gt": int(N), "mask_lens": bad[:10], "n_lens": len(lens)}
        bad_len.append(sc)
json.dump({"ok": ok, "bad": bad_len, "no_gt": no_gt, "problems": problems}, open(out_json, "w"), indent=1)
print("ok:", ok, "bad:", len(bad_len), "no_gt:", len(no_gt))
for sc in bad_len[:10]:
    print(sc, problems[sc])
