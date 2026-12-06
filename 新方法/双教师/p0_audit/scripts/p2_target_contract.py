#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P2-ready target-contract test (proposal 10-P2): generate the six target arms
per admitted (val) scene, validate the hard/ignore contract, and report
per-arm stats. CONTRACT TEST ONLY -- no training is run and no train-side
target is produced; val GT is used only for descriptive precision reporting.
Deployment thresholds still require calibration on D_cal (proposal 7.1).
"""
import argparse
import hashlib
import json
import os
from collections import Counter

import numpy as np

NUM_BASE = 12
NUM_TOTAL = 57
TAU_R = 0.5
TAU_O = 0.5
TAU_MARGIN = 0.1
TAU_U = 0.3        # A-uncertainty bound for override (gate 0.3/0.9)
TAU_OV = 0.9       # O conf for override
GEO_GUARD = 0.6


def build_arms(r, o):
    pi = r["point_index"]
    ai = r["orig_ai"]
    ps = r["ps_pred"]
    tgt = r["orig_target"]
    O3 = o["top1"][pi]
    Ovalid = o["valid"][pi]
    Oconf = o["conf"][pi]
    vtp = r["vlm_top1_prob"]
    vmar = r["vlm_margin"]
    gag = r["geo_ai_agree"]
    n = len(tgt)

    v0 = tgt.astype(np.int32).copy()
    v1 = np.where(ps >= 0, ps, np.where(ai >= 0, ai, -1)).astype(np.int32)
    v2 = np.where(Ovalid, O3.astype(np.int32), -1).astype(np.int32)
    ag = Ovalid & (ai == O3) & (vtp >= TAU_R) & (Oconf >= TAU_O) & (vmar >= TAU_MARGIN)
    v3 = np.where(ag, ai.astype(np.int32), -1).astype(np.int32)
    ov = (Ovalid & (ai != O3) & (Oconf >= TAU_OV) & (vtp <= TAU_U) & (gag >= GEO_GUARD))
    v4 = np.where(ag, ai.astype(np.int32), np.where(ov, O3.astype(np.int32), -1)).astype(np.int32)
    # matched random ignore: v1 with per-scene random -1 matching v4 hard count
    rng = np.random.RandomState(20260818)
    v5 = v1.copy()
    keep_idx = np.flatnonzero(v1 >= 0)
    n_keep = int((v4 >= 0).sum())
    if n_keep < len(keep_idx):
        drop = rng.choice(keep_idx, len(keep_idx) - n_keep, replace=False)
        v5[drop] = -1
    else:
        v5[:] = -1
    return {"v0_vanilla": v0, "v1_regionplc_only": v1, "v2_open3dis_only": v2,
            "v3_agreement": v3, "v4_agree_override": v4, "v5_random_ignore": v5}


def contract_check(name, arr, gt, scene):
    vals = set(np.unique(arr).tolist())
    bad = vals - (set(range(NUM_TOTAL)) | {-1})
    hard = int((arr >= 0).sum())
    ignore = int((arr < 0).sum())
    n = len(arr)
    cls = Counter(arr[arr >= 0].tolist())
    known = gt >= 0
    ok = int(((arr == gt) & known & (arr >= 0)).sum())
    prec = ok / max(hard, 1)
    digest = hashlib.sha256(arr.astype(np.int32).tobytes()).hexdigest()[:16]
    return {
        "arm": name, "scene": scene, "n": n, "hard": hard, "ignore": ignore,
        "loss_effective_points": hard, "coverage": round(hard / max(n, 1), 5),
        "precision_on_known": round(prec, 4),
        "top_classes": cls.most_common(5),
        "values_in_contract": len(bad) == 0, "bad_values": sorted(bad)[:5],
        "sha256_head": digest,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-dir", default="/chencen005/users/duqifei/regionplc_val_evidence/v1")
    ap.add_argument("--o-dir", required=True)
    ap.add_argument("--scenes", default="/tmp/val312_s.txt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()
    scenes = [l.strip() for l in open(args.scenes) if l.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {"version": "p2_contract_v1", "note": "contract test only; no training",
                "scenes": [], "arms": None}
    arm_totals = {}
    n_ok = 0
    for scene in scenes:
        r = np.load(os.path.join(args.r_dir, f"{scene}.npz"))
        o = np.load(os.path.join(args.o_dir, f"{scene}.npz"))
        gt = r["gt"]
        arms = build_arms(r, o)
        rows = []
        for name, arr in arms.items():
            row = contract_check(name, arr, gt, scene)
            rows.append(row)
            t = arm_totals.setdefault(name, {"hard": 0, "prec_ok": 0, "n": 0})
            t["hard"] += row["hard"]
            t["prec_ok"] += int((row["precision_on_known"] * row["hard"]))
            t["n"] += row["n"]
        # persist the target npz (int16, compressed)
        np.savez_compressed(
            os.path.join(args.out_dir, f"{scene}.npz"),
            scene_id=np.array(scene),
            **{k: v.astype(np.int16) for k, v in arms.items()},
        )
        manifest["scenes"].append({"scene": scene, "arms": rows})
        n_ok += 1
        if n_ok % 100 == 0:
            print("processed", n_ok, flush=True)
    manifest["n_scenes"] = n_ok
    manifest["arm_totals"] = {
        k: {"hard": v["hard"], "coverage": round(v["hard"] / max(v["n"], 1), 5)}
        for k, v in arm_totals.items()
    }
    with open(args.manifest, "w") as f:
        json.dump(manifest, f, indent=1)
    print("scenes:", n_ok)
    for k, v in manifest["arm_totals"].items():
        print(f"  {k:22s} hard={v['hard']:10d} coverage={v['coverage']:.4f}")
    # aggregate precision across scenes
    for name in arm_totals:
        t = arm_totals[name]
        print(f"  {name:22s} mean_precision={t['prec_ok']/max(t['hard'],1):.4f}")


if __name__ == "__main__":
    main()
