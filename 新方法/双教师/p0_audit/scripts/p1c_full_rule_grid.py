#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1c: full rule-8.4 simulation with A-uncertainty gate + geometry guard.

Extends P1b: the override arm in P1b lacked tau_R_uncertain and the geometry
guard (proposal 8.4). This pass evaluates a pre-registered gate grid on both
the AI-infill region and the raw/PS region (descriptive; val GT for
evaluation only; thresholds EXPLORATORY -- calibration needs D_cal subset
of D_train before any deployment use).

Outputs per region: agreement / override / full-rule precision & coverage,
plus the gate grid, so the review can see whether ANY full-rule variant
makes override non-negative on infill and what raw/PS looks like.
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
GEO_GUARD = 0.6
GRID = [
    # (tau_R_uncertain, tau_override_conf)
    (0.3, 0.8), (0.4, 0.8), (0.5, 0.8),
    (0.3, 0.9), (0.4, 0.9), (0.5, 0.9),
]


def audit(r_dir, o_dir, scenes, out_json):
    # per-region, per-gate accumulators
    def new_stats():
        return {"n": 0, "hard": 0, "hard_ok": 0, "b2n": 0, "O_valid": 0}

    R = {}
    for region in ("infill", "rawps"):
        R[region] = {}
        for gate in GRID:
            R[region][gate] = {
                "base": new_stats(),
                "agreement": new_stats(),
                "override": new_stats(),
                "rule": new_stats(),
            }
    for scene in scenes:
        r = np.load(os.path.join(r_dir, f"{scene}.npz"))
        o = np.load(os.path.join(o_dir, f"{scene}.npz"))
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
        known = gt >= 0
        inf = known & (ai >= NUM_BASE) & (ai < NUM_TOTAL) & (ps < 0)
        rp = known & (ps >= 0)
        for region, sel in (("infill", inf), ("rawps", rp)):
            s = sel
            for gate in GRID:
                tau_u, tau_ov = gate
                g = R[region][gate]
                g["base"]["n"] += int(s.sum())
                g["base"]["O_valid"] += int((s & Ovalid).sum())
                # agreement
                ag = (s & Ovalid & (ai == O3) & (vtp >= TAU_R)
                      & (Oconf >= TAU_O) & (vmar >= TAU_MARGIN))
                # full override: conflict + O gates + A-uncertain + geometry
                ov = (s & Ovalid & (ai != O3) & (Oconf >= tau_ov)
                      & (vtp <= tau_u) & (gag >= GEO_GUARD))
                for arm, mask, ok_mask in (
                    ("agreement", ag, (ag & (gt == ai))),
                    ("override", ov, (ov & (gt == O3))),
                ):
                    g[arm]["n"] += int(s.sum())
                    g[arm]["hard"] += int(mask.sum())
                    g[arm]["hard_ok"] += int(ok_mask.sum())
                    g[arm]["b2n"] += int((mask & (gt < NUM_BASE)).sum())
                comb = ag | ov
                g["rule"]["n"] += int(s.sum())
                g["rule"]["hard"] += int(comb.sum())
                g["rule"]["hard_ok"] += int(
                    ((ag & (gt == ai)) | (ov & (gt == O3))).sum()
                )
                g["rule"]["b2n"] += int((comb & (gt < NUM_BASE)).sum())

    def fmt(acc):
        return {
            "hard": acc["hard"],
            "precision": float(acc["hard_ok"]) / max(acc["hard"], 1),
            "coverage": float(acc["hard"]) / max(acc["n"], 1),
            "b2n": acc["b2n"],
        }

    out = {}
    for region in R:
        out[region] = {}
        for gate in GRID:
            g = R[region][gate]
            out[region][f"{gate[0]}/{gate[1]}"] = {
                "points": g["base"]["n"], "O_valid": g["base"]["O_valid"],
                "agreement": fmt(g["agreement"]),
                "override": fmt(g["override"]),
                "rule": fmt(g["rule"]),
            }
    with open(out_json, "w") as f:
        json.dump(out, f, indent=1)
    for region in R:
        print(f"=== {region} ===")
        for gate in GRID:
            d = out[region][f"{gate[0]}/{gate[1]}"]
            print(f"gate_u/u_conf {gate[0]}/{gate[1]}: "
                  f"agree {d['agreement']['hard']:8d} @ {d['agreement']['precision']:.3f} "
                  f"(cov {d['agreement']['coverage']:.4f}) | "
                  f"override {d['override']['hard']:8d} @ {d['override']['precision']:.3f} "
                  f"(cov {d['override']['coverage']:.4f}, b2n {d['override']['b2n']}) | "
                  f"rule {d['rule']['hard']:8d} @ {d['rule']['precision']:.3f} "
                  f"(cov {d['rule']['coverage']:.4f})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-dir", default="/chencen005/users/duqifei/regionplc_val_evidence/v1")
    ap.add_argument("--o-dir", required=True)
    ap.add_argument("--scenes", default="/tmp/val312_s.txt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    scenes = [l.strip() for l in open(args.scenes) if l.strip()]
    audit(args.r_dir, args.o_dir, scenes, args.out)


if __name__ == "__main__":
    main()
