#!/usr/bin/env python3
"""Probe 1 (server): locate caches, verify segment200 numbering convention, dump fc stats."""
import os, sys, collections

def find_candidates(root, maxdepth=3):
    hits = []
    for base, dirs, files in os.walk(root):
        depth = base[len(root):].count(os.sep)
        if depth > maxdepth:
            dirs[:] = []
            continue
        for f in files:
            if f.endswith(".pth") and f.startswith("scene"):
                hits.append(os.path.join(base, f))
        if len(hits) > 20000:
            break
    return hits

roots = ["/chencen005/users/duqifei", "/duqifei/duqifei/fewshot"]
for r in roots:
    if not os.path.isdir(r):
        continue
    print(f"== root {r} ==")
    hits = find_candidates(r)
    print("  scene*.pth count:", len(hits))
    for h in hits[:5]:
        print("   ", h)

# segment200 numbering convention check
seg = os.path.join("/datasets/public/ScanNet200/val/scene0011_00", "segment200.npy")
if os.path.isfile(seg):
    import numpy as np
    a = np.load(seg)
    vals = collections.Counter(a.tolist())
    top = vals.most_common(180)
    print("segment200 scene0011_00 dtype", a.dtype, "shape", a.shape)
    print(" distinct values (seg -> count):", sorted([(k, v) for k, v in vals.items() if k >= 0])[:60])
