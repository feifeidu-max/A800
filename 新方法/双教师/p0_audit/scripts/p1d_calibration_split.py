#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exploratory split-half calibration (proposal 8.2 machinery, val-internal).

Splits the 312 val scenes into calib/test halves (scene-hash seeded). On the
calib half we fit monotone (PAV) maps:
    conf   -> P(O correct | O valid)
    vlm_novel_prob -> P(A-ai wrong) on infill
and select thresholds for a 10% target risk. On the test half we evaluate
the selected gates and compare risk@coverage of calibrated vs raw ranking.

EXPLORATORY ONLY: val-internal calibration can never substitute D_cal
subset of D_train (proposal 7.1); it only tests the machinery and the
stability of the risk-coverage trade-off.
"""
import argparse
import json
import os

import numpy as np

NUM_BASE = 12
NUM_TOTAL = 57
TARGET_RISK = 0.10


def pav_fit(x, y, n_bins=20):
    """Monotone-increasing calibrated score via binning + PAV."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    # bin means
    edges = np.linspace(0, len(xs), n_bins + 1).astype(int)
    bx, by, bn = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if hi <= lo:
            continue
        bx.append(float(xs[lo:hi].mean()))
        by.append(float(ys[lo:hi].mean()))
        bn.append(hi - lo)
    bx, by = np.asarray(bx), np.asarray(by)
    # PAV
    vals = [by[0]]
    blocks = [1]
    for v in by[1:]:
        vals.append(v)
        blocks.append(1)
        while len(vals) >= 2 and vals[-1] < vals[-2] - 1e-12:
            merged = (vals[-1] * blocks[-1] + vals[-2] * blocks[-2]) / (
                blocks[-1] + blocks[-2]
            )
            blocks[-2] += blocks[-1]
            vals[-2] = merged
            vals.pop()
            blocks.pop()
    cal = np.repeat(np.asarray(vals), np.asarray(blocks))
    # piecewise-constant map on bin centers
    return bx, cal


def apply_pav(bx, cal, x):
    return np.interp(x, bx, cal, left=cal[0], right=cal[-1])


def audit(r_dir, o_dir, scenes, out_json, seed=20260818):
    h = np.array([int(hash(s) % 2**31) for s in scenes])
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(scenes))
    calib_idx = perm[: len(scenes) // 2]
    test_idx = perm[len(scenes) // 2:]
    calib, test = [scenes[i] for i in calib_idx], [scenes[i] for i in test_idx]

    def load_half(idx_list):
        Xc, Xv, Xa = [], [], []
        yc, yv, ya = [], [], []
        for sc in idx_list:
            r = np.load(os.path.join(r_dir, f"{sc}.npz"))
            o = np.load(os.path.join(o_dir, f"{sc}.npz"))
            pi = r["point_index"]
            gt = r["gt"]
            ai = r["orig_ai"]
            ps = r["ps_pred"]
            O3 = o["top1"][pi]
            Ovalid = o["valid"][pi]
            Oconf = o["conf"][pi]
            vnp = r["vlm_novel_prob"]
            vtp = r["vlm_top1_prob"]
            known = gt >= 0
            j = known & Ovalid
            Xc.append(Oconf[j])
            yc.append((O3[j] == gt[j]).astype(np.float32))
            inf = known & (ai >= NUM_BASE) & (ai < NUM_TOTAL) & (ps < 0)
            Xv.append(vnp[inf])
            yv.append((ai[inf] == gt[inf]).astype(np.float32))
            Xa.append(vtp[inf])
            ya.append((ai[inf] == gt[inf]).astype(np.float32))
        return (
            (np.concatenate(Xc), np.concatenate(yc)),
            (np.concatenate(Xv), np.concatenate(yv)),
            (np.concatenate(Xa), np.concatenate(ya)),
        )

    (cx, cy), (vx, vy), (ax, ay) = load_half(calib)
    (tx, ty), (vtx, vty), (atx, aty) = load_half(test)

    # fit maps on calib
    bc, cc = pav_fit(cx, cy)
    bv, cv = pav_fit(vx, vy)
    ba, ca = pav_fit(ax, ay)
    # select thresholds on calib for target risk
    def select_tau(score, risk, target):
        order = np.argsort(-score)
        ss, rr = score[order], risk[order]
        csum = np.cumsum(rr)
        cnt = np.arange(1, len(ss) + 1)
        # highest score such that cumulative risk <= target
        ok = csum / np.maximum(cnt, 1) <= target
        if not ok.any():
            return float("inf")
        idx = int(np.flatnonzero(ok)[-1])
        return float(ss[idx])

    tau_conf_c = select_tau(bc, 1 - cc, TARGET_RISK)   # conf: risk = 1 - P(correct)
    tau_vlm_c = select_tau(bv, cv, TARGET_RISK)
    tau_vtp_c = select_tau(ba, 1 - ca, TARGET_RISK)

    def risk_coverage(score, risk, cal_score, n_bins=40):
        order = np.argsort(-score)
        ss, rr = score[order], risk[order]
        cuts = np.linspace(0, len(ss), n_bins + 1).astype(int)[1:]
        out = []
        for c in cuts:
            keep = c
            out.append((float(rr[:keep].mean()) if keep else float("nan"),
                        float(keep) / max(len(ss), 1)))
        return out

    res = {
        "n_calib": len(calib), "n_test": len(test),
        "calib_points": {"conf": len(cx), "vlm": len(vx), "vtp": len(ax)},
        "test_points": {"conf": len(tx), "vlm": len(vtx), "vtp": len(atx)},
        "tau_conf_calib": tau_conf_c, "tau_vlm_calib": tau_vlm_c,
        "tau_vtp_calib": tau_vtp_c,
        "calib_risk_at_tau": {
            "conf": float((1 - cc)[bc >= tau_conf_c].mean()) if np.isfinite(tau_conf_c) and (bc >= tau_conf_c).any() else None,
            "vlm": float((1 - cv)[bv >= tau_vlm_c].mean()) if np.isfinite(tau_vlm_c) and (bv >= tau_vlm_c).any() else None,
        },
        "test_risk_at_tau": {
            "conf": float((1 - ty)[tx >= tau_conf_c].mean()) if (tx >= tau_conf_c).any() else None,
            "vlm": float((1 - vty)[vtx >= tau_vlm_c].mean()) if np.isfinite(tau_vlm_c) and (vtx >= tau_vlm_c).any() else None,
        },
        "test_coverage_at_tau": {
            "conf": float((tx >= tau_conf_c).mean()),
            "vlm": float((vtx >= tau_vlm_c).mean()),
        },
        "risk_coverage_test_calib_rank": {
            "conf": risk_coverage(apply_pav(bc, cc, tx), 1 - ty, None),
            "vlm": risk_coverage(apply_pav(bv, cv, vtx), 1 - vty, None),
        },
        "risk_coverage_test_raw_rank": {
            "conf": risk_coverage(tx, 1 - ty, None),
            "vlm": risk_coverage(vtx, 1 - vty, None),
        },
    }
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    print("n_calib", len(calib), "n_test", len(test))
    print("tau_conf", round(tau_conf_c, 4), "tau_vlm", round(tau_vlm_c, 4), "tau_vtp", round(tau_vtp_c, 4))
    print("calib risk@tau: conf", res["calib_risk_at_tau"]["conf"], "vlm", res["calib_risk_at_tau"]["vlm"])
    print("test  risk@tau: conf", res["test_risk_at_tau"]["conf"], "vlm", res["test_risk_at_tau"]["vlm"])
    print("test  coverage@tau: conf", res["test_coverage_at_tau"]["conf"], "vlm", res["test_coverage_at_tau"]["vlm"])
    print("test risk-cov (calib-rank, conf):", res["risk_coverage_test_calib_rank"]["conf"][:6])
    print("test risk-cov (raw-rank,  conf):", res["risk_coverage_test_raw_rank"]["conf"][:6])
    return res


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
