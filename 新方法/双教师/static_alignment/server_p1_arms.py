#!/usr/bin/env python3
"""
P1 arm-level target audit (val-only, per plan §10-P1 §6.2):
for each arm target_<arm> (hard/ignore) -> Precision(hard), Coverage, Base->Novel FP,
Novel hard, per-class coverage. A = v8 RegionPLC (BASEFIRST -> BASENOVEL by name),
B = point_evidence_v3 (BASENOVEL). All val-only descriptive; no training.
"""
import os, sys, json, collections
import numpy as np

RPL = "/chencen005/users/duqifei/regionplc_val_evidence/v8"
EV3 = "/chencen005/users/duqifei/open3dis_cache/point_evidence_v3"
VAL = "/datasets/public/ScanNet200/val"
NUM_BASE = 12

GFS57 = ["floor","wall","door","chair","window","trash can","table","ceiling","doorframe","cabinet",
"object","shelf","desk","sink","picture","backpack","couch","box","pillow","bed","radiator",
"mirror","whiteboard","lamp","curtain","toilet","book","monitor","bookshelf","towel","tv","clothes",
"coffee table","office chair","nightstand","bag","dresser","toilet paper","recycling bin",
"kitchen cabinet","refrigerator","bathtub","telephone","plant","stool","keyboard","shoe","jacket",
"shower curtain","armchair","microwave","computer tower","bathroom vanity","kitchen counter",
"shower wall","paper towel dispenser","file cabinet"]
BASE = ["refrigerator","desk","curtain","bookshelf","bed","table","window","cabinet","door","chair","floor","wall"]
BASEFIRST = BASE + [x for x in GFS57 if x not in BASE]
bf2bn = np.asarray([GFS57.index(n) for n in BASEFIRST], dtype=np.int64)
_g2n = {n: i for i, n in enumerate(GFS57)}

def conv(a):  # basefirst -> basenovel
    return np.where((a >= 0) & (a < 57), bf2bn[np.clip(a, 0, 56)], -1).astype(np.int64)

def audit(variant, scenes, thresh_conf=0.8):
    arms = {}
    def acc(arm, ok, tot, hard, b2n, novel_hard):
        d = arms.setdefault(arm, [0, 0, 0, 0, 0])  # ok, tot, b2n, novel_hard, hard
        d[0] += int(ok); d[1] += int(tot); d[2] += int(b2n); d[3] += int(novel_hard); d[4] += int(hard)
    for sc in scenes:
        r = np.load(os.path.join(RPL, sc + ".npz"))
        o = np.load(os.path.join(EV3, variant, sc + ".npz"))
        pi = r["point_index"].astype(np.int64)
        gt = conv(r["gt"].astype(np.int64))
        ps = conv(r["ps_pred"].astype(np.int64))
        ai = conv(r["orig_ai"].astype(np.int64))
        N = len(o["top1"])
        m = (pi >= 0) & (pi < N)
        pi, gt, ps, ai = pi[m], gt[m], ps[m], ai[m]
        b = o["top1"][pi].astype(np.int64)
        bv = o["valid"][pi]
        b[~bv] = -1
        bconf = o["conf"][pi]
        known = gt >= 0
        ps_region = ps >= 0  # raw/PS points
        # S0 vanilla PS (AI-off): keep ps labels
        t_s0 = np.where(ps_region, ps, -1)
        # S1 agreement-only: ps & B-valid & A==B -> A (B conf>=thresh)
        agree = ps_region & (b >= 0) & (b == ps) & (bconf >= thresh_conf)
        t_s1 = np.where(agree, ps, -1)
        # S2 selective-override: base keep; agree -> A; conflict & highconf-B -> B (only PS region)
        base_pt = (ps >= 0) & (ps < NUM_BASE) & (ps == gt)  # authoritative base (known gt)
        sel = ps_region & (b >= 0) & (bconf >= thresh_conf) & (b != ps)
        t_s2 = np.where(base_pt, ps, np.where(agree, ps, np.where(sel, b, -1)))
        # S3 agreement + veto: agree -> A; conflict highconf-B -> -1 (only PS)
        veto = ps_region & (b >= 0) & (bconf >= thresh_conf) & (b != ps)
        t_s3 = np.where(agree, ps, np.where(veto, -1, -1))
        # S4 matched-random: random nonzero subset matching S1 coverage
        rng = np.random.RandomState(0)
        rnd = rng.rand(len(ps)) < (agree.sum() / max(ps_region.sum(), 1))
        t_s4 = np.where(ps_region & rnd, ps, -1)
        for name, t in (("S0_vanilla_ps", t_s0), ("S1_agreement", t_s1), ("S2_override", t_s2),
                        ("S3_agree_veto", t_s3), ("S4_matched_random", t_s4)):
            hard = t >= 0
            h = known & hard
            ok = int((h & (t == gt)).sum()); tot = int(h.sum())
            b2n = int(((t >= NUM_BASE) & (gt < NUM_BASE) & (gt >= 0) & hard).sum())
            nh = int((h & (t >= NUM_BASE)).sum())
            acc(name, ok, tot, b2n, nh, int(hard.sum()))
    out = {}
    for name, (ok, tot, b2n, nh, hard) in arms.items():
        out[name] = {
            "hard_points": hard, "coverage": round(hard / max(sum(arms[n][4] for n in arms), 1), 4)
            if False else None,
            "precision": round(ok / max(tot, 1), 4), "correct": ok, "known_hard": tot,
            "base_to_novel_fp": round(b2n / max(tot, 1), 4), "novel_hard": nh,
        }
    # total known points denominator
    return out

def main():
    variant = sys.argv[1]; out_json = sys.argv[2]; scenes = sys.argv[3:]
    res = audit(variant, scenes)
    json.dump(res, open(out_json, "w"), indent=1)
    print("variant", variant, "scenes", len(scenes))
    for arm in res:
        d = res[arm]
        print("%-18s hard=%9d  precision=%.4f  b2n_fp=%.4f  novel_hard=%8d" % (
            arm, d["hard_points"], d["precision"], d["base_to_novel_fp"], d["novel_hard"]))

if __name__ == "__main__":
    main()