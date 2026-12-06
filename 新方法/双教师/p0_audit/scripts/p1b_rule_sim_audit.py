#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1b: remaining proposal-mandated offline metrics + rule-v1 exploratory simulation.

Completes proposal sections: 11.2 (OracleGain), P1 split table
(boundary/interior, small/large instance), thin-class harm, 8.4 rule-v1
decision-tree simulation (EXPLORATORY thresholds; val GT used for
evaluation only), and 11.4 matched random-ignore control at equal coverage.

All outputs are descriptive. Thresholds are pre-registered constants; they
MUST NOT be treated as deployment thresholds (calibration requires D_cal
subset of D_train per proposal 7.1).
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

NUM_BASE = 12
NUM_TOTAL = 57

# Pre-registered rule-v1 constants (proposal 8.4 default-ish; EXPLORATORY).
TAU_R = 0.5          # RegionPLC top1 prob for agreement
TAU_O = 0.5          # Open3DIS conf for agreement
TAU_MARGIN = 0.1     # vlm margin floor
TAU_OVERRIDE_VLM = 0.4  # vlm_novel_prob gate for override
TAU_OVERRIDE_CONF = 0.8  # O conf gate for override
BOUNDARY_LO = 0.5    # geo_ai_agree < 0.5 -> boundary stratum
INTERIOR_HI = 0.8    # geo_ai_agree >= 0.8 -> interior stratum
SMALL_INSTANCE = 500  # O3D instance size threshold (points)


def audit(r_dir, o_dir, scenes, out_json):
    agg = {
        "oracle": {"n": 0, "Rok_Ono": 0, "Rno_Ook": 0},
        "strata": defaultdict(lambda: {"n": 0, "O_ok": 0, "O_valid": 0,
                                       "R_ok": 0, "Rno_Ook": 0, "Rno": 0}),
        "rule": defaultdict(lambda: {"n": 0, "ok": 0, "hard": 0,
                                     "hard_ok": 0, "b2n": 0}),
        "random_control": {"n": 0, "hard": 0, "hard_ok": 0, "ok": 0},
        "per_class": defaultdict(lambda: {"n": 0, "O_valid": 0, "O_ok": 0,
                                          "R_ok": 0, "Rno_Ook": 0}),
    }
    rng = np.random.RandomState(20260818)
    for scene in scenes:
        r = np.load(os.path.join(r_dir, f"{scene}.npz"))
        o = np.load(os.path.join(o_dir, f"{scene}.npz"))
        pi = r["point_index"]
        gt = r["gt"]
        ai = r["orig_ai"]
        ps = r["ps_pred"]
        raw = r["raw_pred"]
        vtp = r["vlm_top1_prob"]
        vmar = r["vlm_margin"]
        vnp = r["vlm_novel_prob"]
        gag = r["geo_ai_agree"]
        O3 = o["top1"][pi]
        Ovalid = o["valid"][pi]
        Oconf = o["conf"][pi]
        Oinst = o["instance_id"][pi]
        known = gt >= 0
        # instance size per vertex (O3D valid instances)
        vmask = o["valid"]
        ids = o["instance_id"][vmask]
        uniq, cnt = np.unique(ids, return_counts=True)
        size_map = dict(zip(uniq.tolist(), cnt.tolist()))
        inst_size_arr = np.fromiter(
            (size_map.get(int(i), 0) for i in Oinst), dtype=np.int64, count=len(Oinst)
        )

        j = known & Ovalid
        eR = (ai != gt) & j
        eO = (O3 != gt) & j
        # Oracle gain (11.2)
        agg["oracle"]["n"] += int(j.sum())
        agg["oracle"]["Rok_Ono"] += int((~eR & eO).sum())
        agg["oracle"]["Rno_Ook"] += int((eR & ~eO).sum())

        # strata: boundary / interior (geo_ai_agree), small / large instance
        small_inst = (Oinst >= 0) & (inst_size_arr < SMALL_INSTANCE)
        large_inst = (Oinst >= 0) & (inst_size_arr >= SMALL_INSTANCE)
        for sname, smask in (
            ("boundary", j & (gag < BOUNDARY_LO)),
            ("interior", j & (gag >= INTERIOR_HI)),
            ("small_inst", j & small_inst),
            ("large_inst", j & large_inst),
            ("all_join", j),
        ):
            s = agg["strata"][sname]
            s["n"] += int(smask.sum())
            s["O_valid"] += int(smask.sum())
            s["O_ok"] += int((smask & (O3 == gt)).sum())
            s["R_ok"] += int((smask & (ai == gt)).sum())
            s["Rno"] += int((smask & eR).sum())
            s["Rno_Ook"] += int((smask & eR & ~eO).sum())

        # rule-v1 simulation on AI-infill (exploratory)
        inf = known & (ai >= NUM_BASE) & (ai < NUM_TOTAL) & (ps < 0)
        ru = agg["rule"]
        vanilla_hard = int(inf.sum())
        # vanilla (keep-ai) baseline
        ru["vanilla"]["n"] += vanilla_hard
        ru["vanilla"]["hard"] += vanilla_hard
        ru["vanilla"]["hard_ok"] += int((inf & (ai == gt)).sum())
        ru["vanilla"]["ok"] += int((inf & (ai == gt)).sum())
        ru["vanilla"]["b2n"] += int((inf & (gt < NUM_BASE)).sum())
        # agreement
        ag = inf & Ovalid & (ai == O3) & (vtp >= TAU_R) & (Oconf >= TAU_O) & (vmar >= TAU_MARGIN)
        ru["agreement"]["n"] += int(inf.sum())
        ru["agreement"]["hard"] += int(ag.sum())
        ru["agreement"]["hard_ok"] += int((ag & (gt == ai)).sum())
        # override (conflict, O gated)
        ov = inf & Ovalid & (ai != O3) & (vnp >= TAU_OVERRIDE_VLM) & (Oconf >= TAU_OVERRIDE_CONF)
        ru["override"]["n"] += int(inf.sum())
        ru["override"]["hard"] += int(ov.sum())
        ru["override"]["hard_ok"] += int((ov & (gt == O3)).sum())
        ru["override"]["b2n"] += int((ov & (gt < NUM_BASE)).sum())
        # combined rule (agreement OR override; else -1)
        comb = ag | ov
        ru["rule_v1"]["n"] += int(inf.sum())
        ru["rule_v1"]["hard"] += int(comb.sum())
        ru["rule_v1"]["hard_ok"] += int(
            ((ag & (gt == ai)) | (ov & (gt == O3))).sum()
        )
        # conflict -> ignore count (for dose-matched control)
        n_ignore = int(inf.sum()) - int(comb.sum())
        # matched random-ignore control: same per-scene ignore count, random
        keep_idx = np.flatnonzero(inf)
        keep = np.ones(len(inf), dtype=bool)
        if n_ignore > 0:
            if n_ignore < len(keep_idx):
                drop = rng.choice(keep_idx, n_ignore, replace=False)
                keep[drop] = False
            else:
                keep[:] = False
        keep = keep & inf
        rc = agg["random_control"]
        rc["n"] += int(inf.sum())
        rc["hard"] += int(keep.sum())
        rc["hard_ok"] += int((inf & keep & (ai == gt)).sum())
        rc["ok"] += int((inf & keep & (ai == gt)).sum())
        # per-class
        for c in np.unique(gt[known]):
            m = known & (gt == c)
            pc = agg["per_class"][int(c)]
            pc["n"] += int(m.sum())
            pc["O_valid"] += int((m & Ovalid).sum())
            pc["O_ok"] += int((m & Ovalid & (O3 == gt)).sum())
            pc["R_ok"] += int((m & (ai == gt)).sum())
            pc["Rno_Ook"] += int((m & eR & ~eO).sum())

    def rate(a, b):
        return float(a) / max(b, 1)

    strata_out = {}
    for k, s in agg["strata"].items():
        strata_out[k] = {
            "n": s["n"],
            "O_precision": rate(s["O_ok"], s["O_valid"]),
            "R_precision": rate(s["R_ok"], s["n"]),
            "Q_O_given_R_wrong": rate(s["Rno_Ook"], s["Rno"]),
        }
    rule_out = {}
    for k, s in agg["rule"].items():
        rule_out[k] = {
            "hard": s["hard"], "hard_precision": rate(s["hard_ok"], s["hard"]),
            "coverage": rate(s["hard"], s["n"]),
            "b2n": s["b2n"],
        }
    report = {
        "oracle_gain_O_given_R": rate(agg["oracle"]["Rno_Ook"], agg["oracle"]["n"]),
        "oracle_gain_R_given_O": rate(agg["oracle"]["Rok_Ono"], agg["oracle"]["n"]),
        "strata": strata_out,
        "rule_v1_exploratory": rule_out,
        "random_ignore_control": {
            "hard": agg["random_control"]["hard"],
            "hard_precision": rate(agg["random_control"]["hard_ok"], agg["random_control"]["hard"]),
            "coverage": rate(agg["random_control"]["hard"], agg["random_control"]["n"]),
        },
        "per_class": {c: {k2: v2 for k2, v2 in s.items()} for c, s in agg["per_class"].items()},
    }
    with open(out_json, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({
        "oracle_gain_O_given_R": report["oracle_gain_O_given_R"],
        "oracle_gain_R_given_O": report["oracle_gain_R_given_O"],
        "strata": strata_out,
        "rule_v1": rule_out,
        "random_ignore": report["random_ignore_control"],
    }, indent=1))
    return report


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
