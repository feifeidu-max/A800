#!/usr/bin/env python3
"""
P1-v3: offline teacher-quality & complementarity audit for the static-v3 mapping.

Inputs (server):
  regionplc_val_evidence/v1/<scene>.npz    (RegionPLC A, vertex-keyed via point_index)
  open3dis_cache/point_evidence_v3/{gsam,isb}/<scene>.npz  (Open3DIS B, indexed by raw vertex id)
Anchor: GFS-57 ids; wall(1)/floor(0) are base stuff; B never predicts them -> abstain.

Outputs: JSON with
  - B valid coverage / precision (overall, object-only, PS region, AI region)
  - raw/PS & AI-infill partitions
  - agreement precision, Q_{O|R}, Q_{R|O}, rho_err, OracleGain
  - per-GFS-class coverage and B precision
"""
import os, sys, json, collections
import numpy as np

VAL_ROOT = "/datasets/public/ScanNet200/val"
RPL = "/chencen005/users/duqifei/regionplc_val_evidence/v1"
EV3 = "/chencen005/users/duqifei/open3dis_cache/point_evidence_v3"
NUM_BASE, NUM_TOTAL = 12, 57

def load_scene(sc, variant):
    r = np.load(os.path.join(RPL, sc + ".npz"))
    o = np.load(os.path.join(EV3, variant, sc + ".npz"))
    return r, o

def audit(variant, scenes):
    agg = collections.defaultdict(lambda: [0, 0])  # key -> [ok, tot]
    def add(key, ok, tot):
        agg[key][0] += int(ok)
        agg[key][1] += int(tot)
    per_class = collections.defaultdict(lambda: [0, 0, 0])  # gfs -> [covered, correct, gt_count]
    scene_rows = []
    rho_num = rho_den_a = rho_den_b = 0.0
    agree_ok = agree_tot = 0
    join_a_wrong = join_b_wrong = join_b_correct_given_a_wrong = 0
    for sc in scenes:
        r, o = load_scene(sc, variant)
        gt = r["gt"].astype(np.int64)
        ps = r["ps_pred"].astype(np.int64)
        ai = r["orig_ai"].astype(np.int64)
        pi = r["point_index"].astype(np.int64)
        known = gt >= 0
        pt = pi[known]
        gt_k = gt[known]
        ps_k = ps[known]
        ai_k = ai[known]
        # Open3DIS at those vertices
        ot = o["top1"][pt].astype(np.int64)
        oc = o["conf"][pt].astype(np.float32)
        ov = o["valid"][pt]
        b = ot.copy()
        b[~ov] = -1
        # partitions
        ps_region = ps_k >= 0
        ai_region = ~ps_region & (ai_k >= NUM_BASE) & (ai_k < NUM_TOTAL)
        istuff = (gt_k == 1) | (gt_k == 0)  # wall/floor base stuff
        b_valid = b >= 0
        b_obj = b_valid & ~istuff
        # A label: ps region -> ps_pred; ai region -> orig_ai
        a_lab = np.where(ps_region, ps_k, ai_k).astype(np.int64)
        # 1) B coverage
        add("b_cov_all", int(b_valid.sum()), int(known.sum()))
        add("b_cov_obj", int(b_obj.sum()), int((~istuff).sum()))
        add("b_cov_ps", int((ps_region & b_valid).sum()), int(ps_region.sum()))
        add("b_cov_ai", int((ai_region & b_valid).sum()), int(ai_region.sum()))
        # 2) B precision
        m = b_valid
        add("b_acc_all", int((m & (b == gt_k)).sum()), int(m.sum()))
        m = b_obj
        add("b_acc_obj", int((m & (b == gt_k)).sum()), int(m.sum()))
        m = ps_region & b_valid
        add("b_acc_ps", int((m & (b == gt_k)).sum()), int(m.sum()))
        m = ai_region & b_valid
        add("b_acc_ai", int((m & (b == gt_k)).sum()), int(m.sum()))
        # 3) A precision per region (reference)
        m = ps_region & (a_lab >= 0)
        add("a_acc_ps", int((m & (a_lab == gt_k)).sum()), int(m.sum()))
        m = ai_region & (a_lab >= 0)
        add("a_acc_ai", int((m & (a_lab == gt_k)).sum()), int(m.sum()))
        # 4) agreement / Q / rho on join (both A valid label and B valid)
        a_ok = a_lab == gt_k
        b_ok = b == gt_k
        j = b_valid & (a_lab >= 0)
        ag = j & (a_lab == b)
        agree_ok += int((ag & a_ok).sum()); agree_tot += int(ag.sum())
        a_w = j & ~a_ok
        join_b_correct_given_a_wrong += int((a_w & b_ok).sum())
        join_a_wrong += int(a_w.sum())
        b_w = j & ~b_ok
        join_b_wrong += int(b_w.sum())
        a_wr = ~a_ok.astype(bool); b_wr = ~b_ok.astype(bool)
        e = a_wr.astype(np.float64); g = b_wr.astype(np.float64)
        if j.sum() > 0:
            e = e[j]; g = g[j]
            rho_num += float(np.sum((e - e.mean()) * (g - g.mean())))
            rho_den_a += float(np.sum((e - e.mean()) ** 2))
            rho_den_b += float(np.sum((g - g.mean()) ** 2))
        # 5) per-class coverage
        for gcls in range(NUM_TOTAL):
            in_cls = gt_k == gcls
            if in_cls.sum() == 0:
                continue
            per_class[gcls][0] += int((in_cls & b_valid).sum())
            per_class[gcls][1] += int((in_cls & b_valid & (b == gt_k)).sum())
            per_class[gcls][2] += int(in_cls.sum())
        scene_rows.append((sc, int(b_valid.sum()), int(known.sum())))
    q_or = join_b_correct_given_a_wrong / max(join_a_wrong, 1)
    q_ro = 0.0
    rho = rho_num / (np.sqrt(rho_den_a * rho_den_b) + 1e-12)
    out = {
        "variant": variant, "scenes": len(scenes),
        "B": {k: {"ok": agg[k][0], "tot": agg[k][1],
                  "ratio": round(agg[k][0] / max(agg[k][1], 1), 4)} for k in agg},
        "agreement_precision": round(agree_ok / max(agree_tot, 1), 4),
        "Q_OR": round(q_or, 4),
        "join_A_wrong": join_a_wrong,
        "join_B_wrong": join_b_wrong,
        "rho_err": round(rho, 4),
        "scenes_covered_points": sum(s[1] for s in scene_rows),
        "known_points": sum(s[2] for s in scene_rows),
        "per_class": {
            str(g): {"name": _NAME[g], "gt": per_class[g][2],
                     "covered": per_class[g][0], "correct": per_class[g][1],
                     "cov_frac": round(per_class[g][0] / max(per_class[g][2], 1), 4),
                     "acc": round(per_class[g][1] / max(per_class[g][0], 1), 4)}
            for g in range(NUM_TOTAL) if per_class[g][2] > 0
        },
    }
    return out

_NAME = ["floor", "wall", "door", "chair", "window", "trash can", "table", "ceiling",
         "doorframe", "cabinet", "object", "shelf", "desk", "sink", "picture", "backpack",
         "couch", "box", "pillow", "bed", "radiator", "mirror", "whiteboard", "lamp",
         "curtain", "toilet", "book", "monitor", "bookshelf", "towel", "tv", "clothes",
         "coffee table", "office chair", "nightstand", "bag", "dresser", "toilet paper",
         "recycling bin", "kitchen cabinet", "refrigerator", "bathtub", "telephone",
         "plant", "stool", "keyboard", "shoe", "jacket", "shower curtain", "armchair",
         "microwave", "computer tower", "bathroom vanity", "kitchen counter",
         "shower wall", "paper towel dispenser", "file cabinet"]

def main():
    variant = sys.argv[1]
    out_json = sys.argv[2]
    scenes = sys.argv[3:]
    res = audit(variant, scenes)
    json.dump(res, open(out_json, "w"), indent=1)
    print("variant", variant, "scenes", len(scenes))
    b = res["B"]
    print("coverage: all %.4f | obj %.4f | ps %.4f | ai %.4f" % (
        b["b_cov_all"]["ratio"], b["b_cov_obj"]["ratio"], b["b_cov_ps"]["ratio"], b["b_cov_ai"]["ratio"]))
    print("B precision: all %.4f | obj %.4f | ps %.4f | ai %.4f" % (
        b["b_acc_all"]["ratio"], b["b_acc_obj"]["ratio"], b["b_acc_ps"]["ratio"], b["b_acc_ai"]["ratio"]))
    print("A precision: ps %.4f | ai %.4f" % (b["a_acc_ps"]["ratio"], b["a_acc_ai"]["ratio"]))
    print("agreement precision %.4f  Q_OR %.4f  rho_err %.4f" % (
        res["agreement_precision"], res["Q_OR"], res["rho_err"]))
    print("per-class: gfs | name | cov_frac | acc")
    for g in sorted(int(k) for k in res["per_class"]):
        c = res["per_class"][str(g)]
        print("  %2d %-24s %.3f %.4f" % (g, c["name"], c["cov_frac"], c["acc"]))

if __name__ == "__main__":
    main()