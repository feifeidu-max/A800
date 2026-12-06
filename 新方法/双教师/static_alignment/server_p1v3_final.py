#!/usr/bin/env python3
"""
P1-v3 FINAL: offline teacher-quality & complementarity audit.

Inputs (server):
  regionplc_val_evidence/v8/<scene>.npz   (RegionPLC A, v2 dump: point_index = true vertex
                                           ids after OriginAwareSphereCrop fix; gt/ps/ai are
                                           in fork-BASEFIRST order)
  open3dis_cache/point_evidence_v3/{gsam,isb}/<scene>.npz  (Open3DIS B, BASENOVEL order,
                                           indexed by raw vertex id)

All A-side labels are converted BASEFIRST -> BASENOVEL by class name (bijective).
GT sanity: converted gt must equal pos2g(segment200[point_index]) (alignment check).
Outputs: JSON with coverage/precision/agreement/Q_OR/rho_err/per-class.
"""
import os, sys, json, collections
import numpy as np

RPL = "/chencen005/users/duqifei/regionplc_val_evidence/v8"
EV3 = "/chencen005/users/duqifei/open3dis_cache/point_evidence_v3"
VAL = "/datasets/public/ScanNet200/val"
NUM_BASE, NUM_TOTAL = 12, 57

GFS57 = ["floor","wall","door","chair","window","trash can","table","ceiling","doorframe","cabinet",
"object","shelf","desk","sink","picture","backpack","couch","box","pillow","bed","radiator",
"mirror","whiteboard","lamp","curtain","toilet","book","monitor","bookshelf","towel","tv","clothes",
"coffee table","office chair","nightstand","bag","dresser","toilet paper","recycling bin",
"kitchen cabinet","refrigerator","bathtub","telephone","plant","stool","keyboard","shoe","jacket",
"shower curtain","armchair","microwave","computer tower","bathroom vanity","kitchen counter",
"shower wall","paper towel dispenser","file cabinet"]
BASE = ["refrigerator","desk","curtain","bookshelf","bed","table","window","cabinet","door","chair","floor","wall"]
NOVEL = [x for x in GFS57 if x not in BASE]
BASEFIRST = BASE + NOVEL
assert len(BASEFIRST) == 57
bf2bn = np.asarray([GFS57.index(n) for n in BASEFIRST], dtype=np.int64)

CLASS_LABELS_200 = [
"wall","chair","floor","table","door","couch","cabinet","shelf","desk","office chair","bed",
"pillow","sink","picture","window","toilet","bookshelf","monitor","curtain","book","armchair",
"coffee table","box","refrigerator","lamp","kitchen cabinet","towel","clothes","tv","nightstand",
"counter","dresser","stool","cushion","plant","ceiling","bathtub","end table","dining table",
"keyboard","bag","backpack","toilet paper","printer","tv stand","whiteboard","blanket",
"shower curtain","trash can","closet","stairs","microwave","stove","shoe","computer tower",
"bottle","bin","ottoman","bench","board","washing machine","mirror","copier","basket",
"sofa chair","file cabinet","fan","laptop","shower","paper","person","paper towel dispenser",
"oven","blinds","rack","plate","blackboard","piano","suitcase","rail","radiator","recycling bin",
"container","wardrobe","soap dispenser","telephone","bucket","clock","stand","light",
"laundry basket","pipe","clothes dryer","guitar","toilet paper holder","seat","speaker","column",
"bicycle","ladder","bathroom stall","shower wall","cup","jacket","storage bin","coffee maker",
"dishwasher","paper towel roll","machine","mat","windowsill","bar","toaster","bulletin board",
"ironing board","fireplace","soap dish","kitchen counter","doorframe","toilet paper dispenser",
"mini fridge","fire extinguisher","ball","hat","shower curtain rod","water cooler","paper cutter",
"tray","shower door","pillar","ledge","toaster oven","mouse","toilet seat cover dispenser",
"furniture","cart","storage container","scale","tissue box","light switch","crate","power outlet",
"decoration","sign","projector","closet door","vacuum cleaner","candle","plunger","stuffed animal",
"headphones","dish rack","broom","guitar case","range hood","dustpan","hair dryer","water bottle",
"handicap bar","purse","vent","shower floor","water pitcher","mailbox","bowl","paper bag",
"alarm clock","music stand","projector screen","divider","laundry detergent","bathroom counter",
"object","bathroom vanity","closet wall","laundry hamper","bathroom stall door","ceiling light",
"trash bin","dumbbell","stair rail","tube","bathroom cabinet","cd case","closet rod","coffee kettle",
"structure","shower head","keyboard piano","case of water bottles","coat rack","storage organizer",
"folded chair","fire alarm","power strip","calendar","poster","potted plant","luggage","mattress"]
name2g = {n: i for i, n in enumerate(GFS57)}
pos2g = np.asarray([name2g.get(n, -1) for n in CLASS_LABELS_200], dtype=np.int64)

def audit(variant, scenes):
    agg = collections.defaultdict(lambda: [0, 0])
    def add(key, ok, tot):
        agg[key][0] += int(ok); agg[key][1] += int(tot)
    per_class = collections.defaultdict(lambda: [0, 0, 0])
    scene_rows = []
    rho_num = rho_den_a = rho_den_b = 0.0
    agree_ok = agree_tot = 0
    join_a_wrong = join_b_wrong = join_b_correct_given_a_wrong = 0
    align_ok_scenes = 0; align_sum = 0.0
    for sc in scenes:
        r = np.load(os.path.join(RPL, sc + ".npz"))
        o = np.load(os.path.join(EV3, variant, sc + ".npz"))
        pi = r["point_index"].astype(np.int64)
        gt = r["gt"].astype(np.int64)          # BASEFIRST
        ps = r["ps_pred"].astype(np.int64)     # BASEFIRST
        ai = r["orig_ai"].astype(np.int64)     # BASEFIRST
        raw = r["raw_pred"].astype(np.int64)
        N_full = len(o["top1"])
        valid_pi = (pi >= 0) & (pi < N_full)
        pi = pi[valid_pi]; gt = gt[valid_pi]; ps = ps[valid_pi]; ai = ai[valid_pi]; raw = raw[valid_pi]
        # convert BASEFIRST -> BASENOVEL
        def conv(a):
            return np.where((a >= 0) & (a < 57), bf2bn[np.clip(a, 0, 56)], -1).astype(np.int64)
        gt_bn = conv(gt); ps_bn = conv(ps); ai_bn = conv(ai); raw_bn = conv(raw)
        # alignment check vs segment200
        seg = np.load(os.path.join(VAL, sc, "segment200.npy")).astype(np.int64)
        known = gt_bn >= 0
        if known.sum() > 0:
            m2 = seg[pi[known]]
            mm = m2 < 200
            s2g = pos2g[m2[mm]]
            al = float((s2g == gt_bn[known][mm]).mean()) if mm.sum() else 1.0
            align_sum += al; align_ok_scenes += 1
        b = o["top1"][pi].astype(np.int64)
        b[~o["valid"][pi]] = -1
        known = gt_bn >= 0
        def restricted(m):
            return m & known
        ps_region = restricted(ps_bn >= 0)
        ai_region = restricted(~(ps_bn >= 0) & (ai_bn >= 0))
        istuff = (gt_bn == 1) | (gt_bn == 0)
        b_valid = restricted(b >= 0)
        b_obj = b_valid & ~istuff
        a_lab = np.where(ps_bn >= 0, ps_bn, ai_bn).astype(np.int64)
        add("b_cov_all", int(b_valid.sum()), int(known.sum()))
        add("b_cov_obj", int(b_obj.sum()), int((~istuff).sum()))
        if ps_region.sum():
            add("b_cov_ps", int((ps_region & b_valid).sum()), int(ps_region.sum()))
        if ai_region.sum():
            add("b_cov_ai", int((ai_region & b_valid).sum()), int(ai_region.sum()))
        m = b_valid
        add("b_acc_all", int((m & (b == gt_bn)).sum()), int(m.sum()))
        m = b_obj
        add("b_acc_obj", int((m & (b == gt_bn)).sum()), int(m.sum()))
        m = ps_region & b_valid
        add("b_acc_ps", int((m & (b == gt_bn)).sum()), int(m.sum()))
        m = ai_region & b_valid
        add("b_acc_ai", int((m & (b == gt_bn)).sum()), int(m.sum()))
        m = ps_region & (a_lab >= 0)
        add("a_acc_ps", int((m & (a_lab == gt_bn)).sum()), int(m.sum()))
        m = ai_region & (a_lab >= 0)
        add("a_acc_ai", int((m & (a_lab == gt_bn)).sum()), int(m.sum()))
        a_ok = a_lab == gt_bn
        b_ok = b == gt_bn
        j = b_valid & (a_lab >= 0)
        if j.sum() > 0:
            ag = j & (a_lab == b)
            agree_ok += int((ag & a_ok).sum()); agree_tot += int(ag.sum())
            a_w = j & ~a_ok
            join_b_correct_given_a_wrong += int((a_w & b_ok).sum())
            join_a_wrong += int(a_w.sum())
            b_w = j & ~b_ok
            join_b_wrong += int(b_w.sum())
            e = (~a_ok).astype(np.float64)[j]; g = (~b_ok).astype(np.float64)[j]
            rho_num += float(np.sum((e - e.mean()) * (g - g.mean())))
            rho_den_a += float(np.sum((e - e.mean()) ** 2))
            rho_den_b += float(np.sum((g - g.mean()) ** 2))
        for gcls in range(NUM_TOTAL):
            in_cls = gt_bn == gcls
            if in_cls.sum() == 0:
                continue
            per_class[gcls][0] += int((in_cls & b_valid).sum())
            per_class[gcls][1] += int((in_cls & b_valid & (b == gt_bn)).sum())
            per_class[gcls][2] += int(in_cls.sum())
        scene_rows.append((sc, int(b_valid.sum()), int(known.sum())))
    out = {
        "variant": variant, "scenes": len(scenes),
        "gt_align_mean": round(align_sum / max(align_ok_scenes, 1), 4),
        "B": {k: {"ok": agg[k][0], "tot": agg[k][1], "ratio": round(agg[k][0] / max(agg[k][1], 1), 4)} for k in agg},
        "agreement_precision": round(agree_ok / max(agree_tot, 1), 4),
        "Q_OR": round(join_b_correct_given_a_wrong / max(join_a_wrong, 1), 4),
        "join_A_wrong": join_a_wrong, "join_B_wrong": join_b_wrong,
        "rho_err": round(rho_num / (np.sqrt(rho_den_a * rho_den_b) + 1e-12), 4),
        "per_class": {
            str(g): {"name": GFS57[g], "gt": per_class[g][2], "covered": per_class[g][0],
                     "correct": per_class[g][1],
                     "cov_frac": round(per_class[g][0] / max(per_class[g][2], 1), 4),
                     "acc": round(per_class[g][1] / max(per_class[g][0], 1), 4)}
            for g in range(NUM_TOTAL) if per_class[g][2] > 0
        },
    }
    return out

def main():
    variant = sys.argv[1]
    out_json = sys.argv[2]
    scenes = sys.argv[3:]
    res = audit(variant, scenes)
    json.dump(res, open(out_json, "w"), indent=1)
    print("variant", variant, "scenes", len(scenes), "gt_align_mean", res["gt_align_mean"])
    b = res["B"]
    print("coverage: all %.4f | obj %.4f | ps %.4f | ai %.4f" % (
        b["b_cov_all"]["ratio"], b["b_cov_obj"]["ratio"],
        b["b_cov_ps"]["ratio"], b["b_cov_ai"]["ratio"]))
    print("B precision: all %.4f | obj %.4f | ps %.4f | ai %.4f" % (
        b["b_acc_all"]["ratio"], b["b_acc_obj"]["ratio"],
        b["b_acc_ps"]["ratio"], b["b_acc_ai"]["ratio"]))
    print("A precision: ps %.4f | ai %.4f" % (b["a_acc_ps"]["ratio"], b["a_acc_ai"]["ratio"]))
    print("agreement %.4f  Q_OR %.4f  rho_err %.4f  (join A wrong=%d, B wrong=%d)" % (
        res["agreement_precision"], res["Q_OR"], res["rho_err"],
        res["join_A_wrong"], res["join_B_wrong"]))

if __name__ == "__main__":
    main()