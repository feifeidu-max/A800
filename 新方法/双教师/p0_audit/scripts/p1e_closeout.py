#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1e closeout: worst-10 novel classes, abstention cost, scene-level bootstrap
CIs, and a descriptive P5-preview (anchor-instance propagation headroom).

All offline/descriptive (val GT for evaluation only). The P5 preview measures
the upper-bound-ish headroom of propagating agreement anchors along O3D
instance units onto boundary/fragmented points; it is NOT a training
experiment and its consistency assumption is flagged.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

NUM_BASE = 12
NUM_TOTAL = 57
TAU_R = 0.5
TAU_O = 0.5
TAU_MARGIN = 0.1
TAU_U = 0.3
TAU_OV = 0.9
GEO_GUARD = 0.6
BOUNDARY_LO = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-dir", default="/chencen005/users/duqifei/regionplc_val_evidence/v1")
    ap.add_argument("--o-dir", required=True)
    ap.add_argument("--scenes", default="/tmp/val312_s.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gfs-names", default=None)
    args = ap.parse_args()
    scenes = [l.strip() for l in open(args.scenes) if l.strip()]
    names = None
    if args.gfs_names:
        names = json.load(open(args.gfs_names))

    # per-scene accumulators for bootstrap + totals
    per_scene = {}
    agg = {
        "novel": defaultdict(lambda: {"n": 0, "R_ok": 0, "O_valid": 0, "O_ok": 0,
                                      "agree_ok": 0, "agree_n": 0}),
        "abstain": {"inf": 0, "inf_correct": 0, "rule_hard": 0, "rule_hard_ok": 0,
                    "lost": 0},
        "p5": {"boundary": 0, "boundary_anchor_ok": 0, "prop_points": 0,
               "prop_correct": 0, "inst_with_anchor": 0, "inst_total": 0},
        "agreement": {"n": 0, "ok": 0},
        "rho": [],
    }
    for scene in scenes:
        r = np.load(os.path.join(args.r_dir, f"{scene}.npz"))
        o = np.load(os.path.join(args.o_dir, f"{scene}.npz"))
        pi = r["point_index"]
        gt = r["gt"]
        ai = r["orig_ai"]
        ps = r["ps_pred"]
        vtp = r["vlm_top1_prob"]
        vmar = r["vlm_margin"]
        vnp = r["vlm_novel_prob"]
        gag = r["geo_ai_agree"]
        O3 = o["top1"][pi]
        Ovalid = o["valid"][pi]
        Oconf = o["conf"][pi]
        Oinst = o["instance_id"][pi]
        known = gt >= 0
        j = known & Ovalid
        eR = (ai != gt) & j
        eO = (O3 != gt) & j
        # per-scene agreement precision & rho for bootstrap
        ag_all = j & (ai == O3)
        a_n = int(ag_all.sum())
        a_ok = int((ag_all & (gt == ai)).sum())
        agg["agreement"]["n"] += a_n
        agg["agreement"]["ok"] += a_ok
        if j.sum() > 2:
            v = np.corrcoef(eR.astype(float), eO.astype(float))[0, 1]
            if np.isfinite(v):
                agg["rho"].append(v)
        per_scene[scene] = {"agree_n": a_n, "agree_ok": a_ok, "Rno": int(eR.sum()),
                            "Q_OR": float((eR & ~eO).sum()) / max(int(eR.sum()), 1)}
        # novel per-class
        nov = known & (gt >= NUM_BASE) & (gt < NUM_TOTAL)
        for c in np.unique(gt[nov]):
            m = nov & (gt == c)
            pc = agg["novel"][int(c)]
            pc["n"] += int(m.sum())
            pc["R_ok"] += int((m & (ai == gt)).sum())
            pc["O_valid"] += int((m & Ovalid).sum())
            pc["O_ok"] += int((m & Ovalid & (O3 == gt)).sum())
            agc = m & Ovalid & (ai == O3)
            pc["agree_n"] += int(agc.sum())
            pc["agree_ok"] += int((agc & (gt == ai)).sum())
        # abstention cost (rule-v1 on infill)
        inf = known & (ai >= NUM_BASE) & (ai < NUM_TOTAL) & (ps < 0)
        ag = inf & Ovalid & (ai == O3) & (vtp >= TAU_R) & (Oconf >= TAU_O) & (vmar >= TAU_MARGIN)
        ov = (inf & Ovalid & (ai != O3) & (Oconf >= TAU_OV) & (vtp <= TAU_U) & (gag >= GEO_GUARD))
        comb = ag | ov
        agg["abstain"]["inf"] += int(inf.sum())
        agg["abstain"]["inf_correct"] += int((inf & (ai == gt)).sum())
        agg["abstain"]["rule_hard"] += int(comb.sum())
        agg["abstain"]["rule_hard_ok"] += int(((ag & (gt == ai)) | (ov & (gt == O3))).sum())
        agg["abstain"]["lost"] += int((inf & (ai == gt) & ~comb).sum())
        # P5 preview: anchor-instance propagation on boundary stratum
        boundary = j & (gag < BOUNDARY_LO)
        agg["p5"]["boundary"] += int(boundary.sum())
        anchors = ag  # agreement anchors on infill (high precision)
        # per O3D instance: anchor classes (majority) and boundary points
        inst_ids = np.unique(Oinst[Oinst >= 0])
        agg["p5"]["inst_total"] += len(inst_ids)
        for inst in inst_ids:
            mm = Oinst == inst
            a_pts = mm & anchors
            if not a_pts.any():
                continue
            agg["p5"]["inst_with_anchor"] += 1
            cls, cnt = np.unique(ai[a_pts], return_counts=True)
            anchor_cls = int(cls[np.argmax(cnt)])
            b_pts = mm & boundary
            if not b_pts.any():
                continue
            prop = b_pts
            agg["p5"]["prop_points"] += int(prop.sum())
            agg["p5"]["prop_correct"] += int((prop & (gt == anchor_cls)).sum())
            agg["p5"]["boundary_anchor_ok"] += int((b_pts & (gt == anchor_cls)).sum())

    n_s = len(per_scene)
    rng = np.random.RandomState(20260818)
    sn = np.array([v["agree_n"] for v in per_scene.values()])
    sok = np.array([v["agree_ok"] for v in per_scene.values()])
    sq = np.array([v["Q_OR"] for v in per_scene.values()])
    w = np.array([max(v["Rno"], 1) for v in per_scene.values()])
    boot_agree, boot_q = [], []
    for _ in range(1000):
        idx = rng.randint(0, n_s, n_s)
        boot_agree.append(sok[idx].sum() / max(sn[idx].sum(), 1))
        boot_q.append(np.average(sq[idx], weights=w[idx]))
    rho_arr = np.array(agg["rho"])
    # worst-10 novel classes
    novel_rows = []
    for c, v in agg["novel"].items():
        novel_rows.append({
            "gfs": c, "name": names.get(str(c), f"gfs{c}") if names else f"gfs{c}",
            "n": v["n"], "R_acc": round(v["R_ok"] / max(v["n"], 1), 4),
            "O_valid_frac": round(v["O_valid"] / max(v["n"], 1), 4),
            "O_acc_on_valid": round(v["O_ok"] / max(v["O_valid"], 1), 4),
            "agree_acc": round(v["agree_ok"] / max(v["agree_n"], 1), 4),
            "agree_cov": round(v["agree_n"] / max(v["n"], 1), 4),
        })
    novel_rows.sort(key=lambda x: -x["n"])
    worst10_R = sorted(novel_rows, key=lambda x: x["R_acc"])[:10]
    worst10_Ocov = sorted(novel_rows, key=lambda x: x["O_valid_frac"])[:10]
    out = {
        "novel_classes": novel_rows,
        "worst10_by_R_acc": worst10_R,
        "worst10_by_O_coverage": worst10_Ocov,
        "abstention_cost": {
            "infill_points": agg["abstain"]["inf"],
            "infill_correct_vanilla": agg["abstain"]["inf_correct"],
            "rule_hard": agg["abstain"]["rule_hard"],
            "rule_hard_ok": agg["abstain"]["rule_hard_ok"],
            "correct_lost_by_abstention": agg["abstain"]["lost"],
            "correct_lost_frac_of_infill": round(agg["abstain"]["lost"] / max(agg["abstain"]["inf"], 1), 4),
            "correct_kept_frac_of_vanilla_correct": round(
                agg["abstain"]["rule_hard_ok"] / max(agg["abstain"]["inf_correct"], 1), 4),
        },
        "scene_bootstrap": {
            "agreement_precision": round(agg["agreement"]["ok"] / max(agg["agreement"]["n"], 1), 4),
            "agreement_precision_boot95": [round(float(np.percentile(boot_agree, 2.5)), 4),
                                           round(float(np.percentile(boot_agree, 97.5)), 4)],
            "Q_OR_weighted": round(float(np.average(sq, weights=w)), 4),
            "Q_OR_boot95": [round(float(np.percentile(boot_q, 2.5)), 4),
                            round(float(np.percentile(boot_q, 97.5)), 4)],
            "rho_err_mean": round(float(np.nanmean(rho_arr)), 4),
            "rho_err_boot95": [round(float(np.nanpercentile(rho_arr, 2.5)), 4),
                               round(float(np.nanpercentile(rho_arr, 97.5)), 4)],
        },
        "p5_preview": {
            "boundary_points": agg["p5"]["boundary"],
            "instances_total": agg["p5"]["inst_total"],
            "instances_with_anchor": agg["p5"]["inst_with_anchor"],
            "propagated_boundary_points": agg["p5"]["prop_points"],
            "propagated_correct": agg["p5"]["prop_correct"],
            "propagation_precision": round(agg["p5"]["prop_correct"] / max(agg["p5"]["prop_points"], 1), 4),
            "note": "upper-bound-ish; assumes instance-consistent anchors; not a training experiment",
        },
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("=== abstention cost ===")
    print(json.dumps(out["abstention_cost"], indent=1))
    print("=== bootstrap ===")
    print(json.dumps(out["scene_bootstrap"], indent=1))
    print("=== P5 preview ===")
    print(json.dumps(out["p5_preview"], indent=1))
    print("=== worst-10 by R acc ===")
    for r in worst10_R:
        print(f"  {r['name']:22s} n={r['n']:8d} R_acc={r['R_acc']:.3f} O_cov={r['O_valid_frac']:.3f} O_acc={r['O_acc_on_valid']:.3f} agree={r['agree_acc']:.3f}")
    print("=== worst-10 by O coverage ===")
    for r in worst10_Ocov:
        print(f"  {r['name']:22s} n={r['n']:8d} O_cov={r['O_valid_frac']:.3f} O_acc={r['O_acc_on_valid']:.3f}")


if __name__ == "__main__":
    main()
