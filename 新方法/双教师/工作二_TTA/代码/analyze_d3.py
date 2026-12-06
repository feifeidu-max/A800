#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""D3 offline analysis: scene class-prior statistics + JS divergences.

Usage: python analyze_d3.py fold1_val.json
"""
import json
import sys

import numpy as np


def js(p, q):
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)
    out = 0.0
    mask = p > 0
    out += 0.5 * np.sum(p[mask] * np.log(p[mask] / np.maximum(m[mask], 1e-12)))
    mask = q > 0
    out += 0.5 * np.sum(q[mask] * np.log(q[mask] / np.maximum(m[mask], 1e-12)))
    return float(out)


def main(path):
    d = json.load(open(path))
    scenes = d["per_scene"]
    P = np.array([s["pred_hist"] for s in scenes], dtype=np.float64)
    G = np.array([s["gt_hist"] for s in scenes], dtype=np.float64)
    P /= np.maximum(P.sum(1, keepdims=True), 1e-12)
    G /= np.maximum(G.sum(1, keepdims=True), 1e-12)
    n, k = P.shape
    gp, gg = P.mean(0), G.mean(0)

    js_pg = np.array([js(p, g) for p, g in zip(P, G)])
    js_p_glob = np.array([js(p, gp) for p in P])
    js_g_glob = np.array([js(g, gg) for g in G])

    rng = np.random.default_rng(0)
    sel = rng.choice(n, size=min(120, n), replace=False)
    pair = [js(P[i], P[j]) for i in sel for j in sel if i < j]
    pair_g = [js(G[i], G[j]) for i in sel for j in sel if i < j]

    # class coverage: gt-present but never predicted
    gt_pos = G > 0
    miss = (gt_pos & (P <= 1e-12)).sum(1)
    n_gt = gt_pos.sum(1)

    # how much of the gt mass sits on classes the model never predicts
    mass_miss = ((G * (P <= 1e-12)).sum(1))

    print("file:", path)
    print("scenes:", n, "classes:", k)
    print("JS(pred, gt) per scene      mean %.4f  p50 %.4f  p90 %.4f" % (
        js_pg.mean(), np.percentile(js_pg, 50), np.percentile(js_pg, 90)))
    print("JS(scene pred, global pred) mean %.4f  p50 %.4f  p90 %.4f" % (
        js_p_glob.mean(), np.percentile(js_p_glob, 50), np.percentile(js_p_glob, 90)))
    print("JS(scene gt,   global gt)   mean %.4f  p50 %.4f  p90 %.4f" % (
        js_g_glob.mean(), np.percentile(js_g_glob, 50), np.percentile(js_g_glob, 90)))
    print("JS(pred_i, pred_j) pairwise mean %.4f  p90 %.4f" % (
        float(np.mean(pair)), float(np.percentile(pair, 90))))
    print("JS(gt_i,   gt_j)   pairwise mean %.4f  p90 %.4f" % (
        float(np.mean(pair_g)), float(np.percentile(pair_g, 90))))
    print("classes gt-present-but-unpredicted: mean %.2f of %.2f gt classes" % (
        miss.mean(), n_gt.mean()))
    print("gt mass on unpredicted classes: mean %.4f  p90 %.4f" % (
        mass_miss.mean(), np.percentile(mass_miss, 90)))
    print("argmax pred class distribution (top10):", np.argsort(-gp)[:10].tolist())
    print("argmax gt   class distribution (top10):", np.argsort(-gg)[:10].tolist())


if __name__ == "__main__":
    main(sys.argv[1])
