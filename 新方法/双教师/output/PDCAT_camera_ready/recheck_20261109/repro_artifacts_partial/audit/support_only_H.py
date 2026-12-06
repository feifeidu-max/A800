"""Support-only reproduction of the high-noise set H.

Question for reviewers 1/3: which annotations define H in Eq.(5)?
Here we recompute per-class instance-teacher precision using ONLY the
support scenes of each fold (225 scenes, the permitted annotation budget),
then apply the paper's rule (precision < 0.5 and predicted mass >= 2e5).

Mass is counted over all training scenes, which is label-free.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

EV = "/chencen005/users/duqifei/open3dis_cache/point_evidence_v4/isb/train"
GT_ROOT = "/datasets/public/ScanNet200/train"
SUP_DIR = "/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200"
AUD = "/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/audit_train_rerun_20260911.json"

sys.path.insert(0, "/duqifei/duqifei/fewshot/HOP3D")
try:
    from pointcept.datasets.preprocessing.scannet.meta_data.scannet200_constants import CLASS_LABELS_200
except Exception:
    from pointcept.datasets.preprocessing.scannet.meta_data import CLASS_LABELS_200

NAMES57 = ['floor', 'wall', 'door', 'chair', 'window', 'trash can', 'table', 'ceiling', 'doorframe',
           'cabinet', 'object', 'shelf', 'desk', 'sink', 'picture', 'backpack', 'couch', 'box', 'pillow', 'bed',
           'radiator', 'mirror', 'whiteboard', 'lamp', 'curtain', 'toilet', 'book', 'monitor', 'bookshelf', 'towel',
           'tv', 'clothes', 'coffee table', 'office chair', 'nightstand', 'bag', 'dresser', 'toilet paper',
           'recycling bin', 'kitchen cabinet', 'refrigerator', 'bathtub', 'telephone', 'plant', 'stool', 'keyboard',
           'shoe', 'jacket', 'shower curtain', 'armchair', 'microwave', 'computer tower', 'bathroom vanity',
           'kitchen counter', 'shower wall', 'paper towel dispenser', 'file cabinet']
BASE_IDS = {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}
CFG_BN = [5, 8, 10, 11, 13, 17, 20, 22, 23, 25, 27, 32, 33, 35, 36, 38, 46, 50, 53, 54, 55, 56]

pos_by_name = {n: i for i, n in enumerate(CLASS_LABELS_200)}
gfsid2pos = np.array([pos_by_name[n] for n in NAMES57], dtype=np.int64)
pos2gfs = -np.ones(200, dtype=np.int64)
for gi, p in enumerate(gfsid2pos):
    pos2gfs[p] = gi
K = 57

folds = {}
for tag in ("10", "20", "30", "40", "50"):
    p = os.path.join(SUP_DIR, f"sc200_regis_5_{tag}.txt")
    with open(p) as f:
        folds[tag] = [os.path.basename(ln.split()[-1]) for ln in f if ln.strip()]
print({k: len(v) for k, v in folds.items()}, flush=True)

scene2folds = defaultdict(list)
for tag, lst in folds.items():
    for s in lst:
        scene2folds[s].append(tag)
print("union_support_scenes", len(scene2folds), flush=True)

conf = {tag: np.zeros((K, K), dtype=np.int64) for tag in folds}
done = 0
for sid, tags in sorted(scene2folds.items()):
    evp = os.path.join(EV, sid + ".npz")
    gtp = os.path.join(GT_ROOT, sid, "segment200.npy")
    if not (os.path.exists(evp) and os.path.exists(gtp)):
        print("MISSING", sid, os.path.exists(evp), os.path.exists(gtp), flush=True)
        continue
    d = np.load(evp)
    top1 = d["top1"].astype(np.int32)
    valid = d["valid"]
    seg = np.load(gtp).reshape(-1).astype(np.int64)
    n = min(len(top1), len(seg))
    top1, valid, seg = top1[:n], valid[:n], seg[:n]
    gt = np.full(n, K, dtype=np.int64)
    m = (seg >= 0) & (seg < 200)
    g = pos2gfs[seg[m]]
    gt[m] = np.where(g >= 0, g, K)
    v = valid & (top1 >= 0) & (top1 < K)
    # 2-D accumulate via bincount
    idx = gt[v] * K + top1[v]
    bc = np.bincount(idx, minlength=(K + 1) * K).reshape(K + 1, K)[:K]
    for tag in tags:
        conf[tag] += bc
    done += 1
    if done % 100 == 0:
        print("scenes_done", done, flush=True)

aud = json.load(open(AUD))["classes"]
mass = np.zeros(K, dtype=np.int64)
for i, nm in enumerate(NAMES57):
    st = aud.get(nm)
    if st:
        mass[i] = st["pred"]

out = {}
for tag, cm in conf.items():
    pred_tot = cm.sum(0)
    diag = np.diag(cm)
    prec = np.where(pred_tot > 0, diag / np.maximum(pred_tot, 1), np.nan)
    sel = [c for c in range(K) if c not in BASE_IDS and np.isfinite(prec[c]) and prec[c] < 0.5 and mass[c] >= 2e5]
    out[tag] = {"support_precision": {NAMES57[c]: round(float(prec[c]), 4) for c in range(K) if np.isfinite(prec[c])},
                "selected_bn": sel}
    print(f"--- fold {tag}: selected {len(sel)} | overlap_with_cfg {len(set(sel) & set(CFG_BN))} ---", flush=True)
    print("selected", sel, flush=True)
    print("cfg_only ", sorted(set(CFG_BN) - set(sel)), flush=True)
    print("sup_only ", sorted(set(sel) - set(CFG_BN)), flush=True)

json.dump(out, open("/duqifei/duqifei/chk_pdcat/support_only_H.json", "w"), indent=1)
print("saved", flush=True)
