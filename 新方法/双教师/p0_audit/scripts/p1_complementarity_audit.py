#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1 offline complementarity audit (dual-teacher, val 312, GT for evaluation only).

Joins per scene:
  A = RegionPLC keyed dump  (regionplc_val_evidence/v1/<scene>.npz; vertex-keyed)
  B = Open3DIS point evidence (open3dis_cache/point_evidence_v2/{isb,gsam}/<scene>.npz)
  GT is carried inside the RegionPLC dump (fork lookup already applied).

Reports (proposal P1 table + 11.1-11.4):
  Acc_R (raw/ps/ai), Acc_O, valid coverage, Q_{O|R}, Q_{R|O}, rho_err,
  agreement precision, override precision, AI-infill split, Base->Novel FP,
  per-class thin-tail harm, risk-coverage curves, rule-v1 hard/ignore simulation.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

NUM_BASE = 12
NUM_TOTAL = 57


def load_scene(r_dir, o_dir, scene):
    r = np.load(os.path.join(r_dir, f"{scene}.npz"))
    o = np.load(os.path.join(o_dir, f"{scene}.npz"))
    return r, o


def audit(r_dir, o_dir, scenes, out_json, min_join_frac=0.0):
    # accumulators (point-level)
    acc = defaultdict(lambda: {"n": 0, "ok": 0})
    for k in ("ps_valid", "ai_valid"):
        acc[k] = {"n": 0, "ok": 0}
    join = {"n": 0, "Rok_Ook": 0, "Rok_Ono": 0, "Rno_Ook": 0, "Rno_Ono": 0,
            "Rok": 0, "Ook": 0, "Rno": 0, "Ono": 0}
    agree = {"n": 0, "ok": 0}
    override = {"n": 0, "ok": 0}
    infill = {"n": 0, "ok_O": 0, "ok_R": 0, "both": 0, "neither": 0,
              "O_valid": 0, "O_valid_ok": 0}
    rawps = {"n": 0, "ok_R": 0, "ok_O": 0, "O_valid": 0, "O_valid_ok": 0}
    b2n = {"n": 0, "fp_O": 0, "fp_R": 0}
    per_class = defaultdict(lambda: {"n": 0, "O_ok": 0, "O_valid": 0, "R_ok": 0,
                                     "R_novel_ok": 0})
    rho_xy = []
    risk_tau = {"conf": defaultdict(lambda: {"keep": 0, "wrong": 0, "denom": 0}),
                "vlm": defaultdict(lambda: {"keep": 0, "wrong": 0, "denom": 0})}
    errs_R = []
    errs_O = []
    scene_metrics = []
    n_scenes = 0
    for scene in scenes:
        r, o = load_scene(r_dir, o_dir, scene)
        pi = r["point_index"]
        gt = r["gt"]
        raw_pred = r["raw_pred"]
        ps_pred = r["ps_pred"]
        ai = r["orig_ai"]
        O3 = o["top1"][pi]
        Ovalid = o["valid"][pi]
        Oconf = o["conf"][pi]
        vlm_np = r["vlm_novel_prob"]
        known = gt >= 0
        nk = int(known.sum())
        if nk == 0:
            continue
        # ---- teacher A margins ----
        raw_ok = (raw_pred == gt) & known
        ps_ok = (ps_pred == gt) & known
        ai_ok = (ai == gt) & known
        for name, m in (("raw", raw_ok), ("ps", ps_ok), ("ai", ai_ok)):
            acc[name]["n"] += int(known.sum())
            acc[name]["ok"] += int(m.sum())
        # valid-restricted accuracies (points where the source has a label)
        v_ps = known & (ps_pred >= 0)
        v_ai = known & (ai >= 0)
        acc["ps_valid"]["n"] += int(v_ps.sum())
        acc["ps_valid"]["ok"] += int((v_ps & (ps_pred == gt)).sum())
        acc["ai_valid"]["n"] += int(v_ai.sum())
        acc["ai_valid"]["ok"] += int((v_ai & (ai == gt)).sum())
        # ---- teacher B ----
        o3_ok = (O3 == gt) & known & Ovalid
        acc["o3"]["n"] += int((known & Ovalid).sum())
        acc["o3"]["ok"] += int(o3_ok.sum())
        # ---- join (both available; known GT) ----
        j = known & Ovalid
        nj = int(j.sum())
        join["n"] += nj
        eR = (ai != gt) & j
        eO = (O3 != gt) & j
        join["Rok"] += int((~eR).sum())
        join["Ook"] += int((~eO).sum())
        join["Rno"] += int(eR.sum())
        join["Ono"] += int(eO.sum())
        join["Rok_Ook"] += int((~eR & ~eO).sum())
        join["Rok_Ono"] += int((~eR & eO).sum())
        join["Rno_Ook"] += int((eR & ~eO).sum())
        join["Rno_Ono"] += int((eR & eO).sum())
        if nj:
            errs_R.append(eR)
            errs_O.append(eO)
        # ---- agreement ----
        ag = j & (ai == O3)
        agree["n"] += int(ag.sum())
        agree["ok"] += int((ag & (gt == ai)).sum())
        # ---- override candidates (R wrong & O valid); precision = Q_{O|R} ----
        ov = j & eR
        override["n"] += int(ov.sum())
        override["ok"] += int((ov & (gt == O3)).sum())
        # ---- source splits ----
        inf = known & (ai >= NUM_BASE) & (ai < NUM_TOTAL) & (ps_pred < 0)
        infill["n"] += int(inf.sum())
        infill["ok_O"] += int((inf & Ovalid & (O3 == gt)).sum())
        infill["ok_R"] += int((inf & (ai == gt)).sum())
        infill["both"] += int((inf & Ovalid & (O3 == gt) & (ai == gt)).sum())
        infill["neither"] += int((inf & Ovalid & (O3 != gt) & (ai != gt)).sum())
        infill["O_valid"] += int((inf & Ovalid).sum())
        infill["O_valid_ok"] += int((inf & Ovalid & (O3 == gt)).sum())
        rp = known & (ps_pred >= 0)
        rawps["n"] += int(rp.sum())
        rawps["ok_R"] += int((rp & (ps_pred == gt)).sum())
        rawps["ok_O"] += int((rp & Ovalid & (O3 == gt)).sum())
        rawps["O_valid"] += int((rp & Ovalid).sum())
        rawps["O_valid_ok"] += int((rp & Ovalid & (O3 == gt)).sum())
        # ---- Base->Novel FP ----
        b = known & (gt < NUM_BASE)
        b2n["n"] += int(b.sum())
        b2n["fp_O"] += int((b & Ovalid & (O3 >= NUM_BASE)).sum())
        b2n["fp_R"] += int((b & (ai >= NUM_BASE)).sum())
        # ---- per class ----
        for c in np.unique(gt[known]):
            m = known & (gt == c)
            per_class[int(c)]["n"] += int(m.sum())
            per_class[int(c)]["O_valid"] += int((m & Ovalid).sum())
            per_class[int(c)]["O_ok"] += int((m & Ovalid & (O3 == gt)).sum())
            per_class[int(c)]["R_ok"] += int((m & (ai == gt)).sum())
            per_class[int(c)]["R_novel_ok"] += int(
                (m & (ai == gt) & (ai >= NUM_BASE)).sum()
            )
        # ---- risk-coverage (AI-infill, O3D conf & VLM novel prob) ----
        for tau in [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]:
            keep = inf & Ovalid & (Oconf >= tau)
            if keep.sum() > 0:
                risk_tau["conf"][tau]["keep"] += int(keep.sum())
                risk_tau["conf"][tau]["wrong"] += int(((keep) & (O3 != gt)).sum())
            keep2 = inf & (vlm_np >= tau)
            if keep2.sum() > 0:
                risk_tau["vlm"][tau]["keep"] += int(keep2.sum())
                risk_tau["vlm"][tau]["wrong"] += int(((keep2) & (ai != gt)).sum())
                risk_tau["vlm"][tau]["denom"] += int(inf.sum())
        scene_metrics.append({
            "scene": scene, "known": nk, "O_valid_frac": float((known & Ovalid).sum()) / nk,
            "Q_O_given_R_wrong": (float(join["Rno_Ook"]) / max(join["Rno"], 1)),
        })
        n_scenes += 1
    # ---- aggregate stats ----
    def rate(x): return float(x["ok"]) / max(x["n"], 1)
    Q_OR = float(join["Rno_Ook"]) / max(join["Rno"], 1)
    Q_RO = float(join["Rok_Ono"]) / max(join["Ono"], 1)
    errs = np.concatenate(errs_R), np.concatenate(errs_O)
    rho = float(np.corrcoef(errs[0].astype(float), errs[1].astype(float))[0, 1]) if errs[0].size else None
    report = {
        "n_scenes": n_scenes,
        "acc_R_raw": rate(acc["raw"]),
        "acc_R_ps": rate(acc["ps"]),
        "acc_R_ai": rate(acc["ai"]),
        "acc_O": rate(acc["o3"]),
        "join_points": join["n"],
        "Q_O_given_R_wrong": Q_OR,
        "Q_O_given_R_wrong_boot95": None,
        "override_precision": Q_OR,
        "Q_R_given_O_wrong": Q_RO,
        "rho_err": rho,
        "agreement_precision": rate(agree),
        "override_precision": rate(override),
        "infill_split": {k: infill[k] for k in ("n", "ok_O", "ok_R", "both", "neither", "O_valid", "O_valid_ok")},
        "infill_O_precision_on_valid": float(infill["O_valid_ok"]) / max(infill["O_valid"], 1),
        "rawps_split": {k: rawps[k] for k in ("n", "ok_R", "ok_O", "O_valid", "O_valid_ok")},
        "rawps_O_precision_on_valid": float(rawps["O_valid_ok"]) / max(rawps["O_valid"], 1),
        "b2n_fp_O_rate": float(b2n["fp_O"]) / max(b2n["n"], 1),
        "b2n_fp_R_rate": float(b2n["fp_R"]) / max(b2n["n"], 1),
        "per_class": {c: v for c, v in per_class.items()},
        "risk_coverage_conf": {str(t): {"keep": v["keep"], "wrong": v["wrong"]} for t, v in risk_tau["conf"].items()},
        "risk_coverage_vlm": {str(t): {"keep": v["keep"], "wrong": v["wrong"], "denom": v["denom"]} for t, v in risk_tau["vlm"].items()},
        "acc_R_ps_valid": rate(acc["ps_valid"]),
        "acc_R_ai_valid": rate(acc["ai_valid"]),
        "scene_level_Q_O_given_R_wrong": [s for s in scene_metrics],
    }
    # scene-level bootstrap CI (1000 iters)
    rng = np.random.RandomState(20260818)
    n_sc = len(scene_metrics)
    q_boot, a_boot = [], []
    sq = np.array([s["Q_O_given_R_wrong"] for s in scene_metrics])
    sa = np.array([s["known"] for s in scene_metrics])
    for _ in range(1000):
        idx = rng.randint(0, n_sc, n_sc)
        q_boot.append(np.average(sq[idx], weights=sa[idx]))
    report["Q_O_given_R_wrong_boot95"] = [
        round(float(np.percentile(q_boot, 2.5)), 4),
        round(float(np.percentile(q_boot, 97.5)), 4),
    ]
    with open(out_json, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in (
        "n_scenes", "acc_R_raw", "acc_R_ps", "acc_R_ai", "acc_O", "join_points",
        "Q_O_given_R_wrong", "Q_R_given_O_wrong", "rho_err",
        "agreement_precision", "override_precision",
        "infill_O_precision_on_valid", "rawps_O_precision_on_valid",
        "b2n_fp_O_rate", "b2n_fp_R_rate")}, indent=1))
    print("risk_coverage_conf:", {k: v for k, v in report["risk_coverage_conf"].items()})
    print("risk_coverage_vlm:", {k: (v["keep"], round(v["wrong"] / max(v["keep"], 1), 4), v["denom"]) for k, v in report["risk_coverage_vlm"].items()})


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
