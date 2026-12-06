import numpy as np, json, sys

def show(p):
    d = np.load(p)
    print(p)
    for k in d.keys():
        print("   ", k, d[k].dtype, d[k].shape)

show("/chencen005/users/duqifei/regionplc_val_evidence/v1/scene0011_00.npz")
for v in ["gsam", "isb"]:
    show("/chencen005/users/duqifei/open3dis_cache/point_evidence_v3/%s/scene0011_00.npz" % v)