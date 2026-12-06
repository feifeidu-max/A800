#!/usr/bin/env python3
"""
P1 arm-level target audit v2 (val-only, plan §10-P1/§6.2).
Per arm: S0 vanilla PS, S1 agreement-only, S2 selective-override,
S3 agreement+veto, S4 matched-random (same hard count as S1).
Metrics on KNOWN-GT points only: Precision(hard), Coverage(hard/known),
Base->Novel FP. Cross-check: S0 precision must equal P1-v3 A-ps precision.
A = v8 RegionPLC (basefirst -> basenovel), B = point_evidence_v3 (basenovel).
"""
import os, sys, json
import numpy as np

RPL = "/chencen005/users/duqifei/regionplc_val_evidence/v8"
EV3 = "/chencen005/users/duqifei/open3dis_cache/point_evidence_v3"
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

def conv(a):
    return np.where((a >= 0) & (a < 57), bf2bn[np.clip(a, 0, 56)], -1).astype(np.int64)

ARMS = ["S0", "S1", "S2", "S3", "S4"]

def main():
    variant = sys.argv[1]; out_json = sys.argv[2]; scenes = sys.argv[3:]
    thresh_conf = 0.8
    stats = {a: [0, 0, 0, 0] for a in ARMS}  # ok, hard(known), b2n, hard_all
    known_total = 0
    rng = np.random.RandomState(0)
    for sc in scenes:
        r = np.load(os.path.join(RPL, sc + ".npz"))
        o = np.load(os.path.join(EV3, variant, sc + ".npz"))
        pi = r["point_index"].astype(np.int64)
        gt = conv(r["gt"].astype(np.int64))
        ps = conv(r["ps_pred"].astype(np.int64))
        N = len(o["top1"])
        m = (pi >= 0) & (pi < N)
        pi, gt, ps = pi[m], gt[m], ps[m]
        b = o["top1"][pi].astype(np.int64)
        ov = o["valid"][pi]
        b[~ov] = -1
        bconf = o["conf"][pi].astype(np.float32)
        known = gt >= 0
        ps_region = ps >= 0
        known_total += int(known.sum())
        agree = ps_region & (b >= 0) & (b == ps) & (bconf >= thresh_conf)
        conflict_hi = ps_region & (b >= 0) & (bconf >= thresh_conf) & (b != ps)
        t = {
            "S0": np.where(ps_region, ps, -1),
            "S1": np.where(agree, ps, -1),
            "S3": np.where(agree, ps, np.where(conflict_hi, -1, -1)),
        }
        # S2 selective-override (val descriptive; "authoritative base" = known base gt for floor)
        tS2 = np.full(len(ps), -1, dtype=np.int64)
        m_base = ps_region & (ps < NUM_BASE)
        tS2[m_base] = ps[m_base]                             # base protected (keep A)
        sl = ps_region & (ps >= NUM_BASE)                    # novel PS region only
        m_agree = sl & agree
        tS2[m_agree] = ps[m_agree]                           # agree -> A
        m_ov = sl & conflict_hi
        tS2[m_ov] = b[m_ov]                                  # conflict+high-conf -> B override
        t["S2"] = tS2
        # S4: matched random with S1's known-hard count budget
        n_budget = int(np.sum(known & (t["S1"] >= 0)))
        cand = known & ps_region
        idx_cand = np.flatnonzero(cand)
        np.random.shuffle(idx_cand)
        keep = np.zeros(len(ps), dtype=bool)
        keep[idx_cand[:min(n_budget, len(idx_cand))]] = True
        t["S4"] = np.where(keep, ps, -1)

        for a in ARMS:
            ta = t[a]
            hard = ta >= 0
            h = known & hard
            ok = int(np.sum(h & (ta == gt)))
            tot = int(np.sum(h))
            b2n = int(np.sum(h & (ta >= NUM_BASE) & (gt < NUM_BASE)))
            stats[a][0] += ok; stats[a][1] += tot; stats[a][2] += b2n; stats[a][3] += int(np.sum(hard))
    res = {}
    for a in ARMS:
        ok, tot, b2n, hard_all = stats[a]
        res[a] = {
            "hard_points": hard_all,
            "precision": round(ok / max(tot, 1), 4),
            "coverage_of_known": round(tot / max(known_total, 1), 4),
            "base_to_novel_fp_rate": round(b2n / max(tot, 1), 4),
            "good": ok, "known_hard": tot,
        }
    json.dump(res, open(out_json, "w"), indent=1)
    print("variant", variant, "scenes", len(scenes), "known_points", known_total)
    for a in ARMS:
        d = res[a]
        print("%-3s hard=%9d prec=%.4f cov=%.4f b2n=%.4f" % (
            a, d["hard_points"], d["precision"], d["coverage_of_known"], d["base_to_novel_fp_rate"]))

if __name__ == "__main__":
    main()