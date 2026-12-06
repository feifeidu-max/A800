#!/usr/bin/env python3
"""Paired statistics for the plan's runnable arms (plan §11.3 / §12).
Reads /chencen005/users/duqifei/results_regis.json, reports per-regis HM and
paired mean±std deltas for:
  - AI factor   (HOP3D):  S0-H(off)  vs S0-H-on(on)
  - Student factor(off):  S0-H(HOP3D) vs S0-G(GFS-VL)   (+ explicit schedule note)
"""
import json, sys, numpy as np

OUT = "/chencen005/users/duqifei/results_regis.json"
try:
    d = json.load(open(OUT))
except Exception:
    d = {}

def hm(arm, r):
    e = d.get(arm, {}).get(str(r), {})
    return e.get("HM") if e.get("has_final") else None

def series(arm):
    return [hm(arm, r) for r in range(1, 6)]

def report():
    print("Per-arm per-regis HM (regis1..5):")
    for arm in ["s0h", "s0hon", "s0g"]:
        s = series(arm)
        vals = [v for v in s if v is not None]
        mean = float(np.mean(vals)) if vals else float("nan")
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
        print("  %-6s %s   mean=%.4f std=%.4f n=%d" % (
            arm, " ".join("%.4f" % v if v is not None else "    -" for v in s),
            mean, std, len(vals)))
    print("\nPaired deltas (per regis, mean±std, +count/5):")
    def pair(a, b, label):
        ds = []
        for r in range(1, 6):
            x = hm(a, r); y = hm(b, r)
            if x is not None and y is not None:
                ds.append(x - y)
        if ds:
            print("  %-28s mean=%+.4f std=%.4f (+)={%d/5}" % (label, np.mean(ds), np.std(ds, ddof=1) if len(ds) > 1 else 0.0, sum(1 for z in ds if z > 0)))
        else:
            print("  %-28s (no complete regis pair yet)" % label)
    pair("s0h", "s0hon", "AI-off - AI-on  (HOP3D)")
    pair("s0h", "s0g",  "HOP3D - GFS-VL (AI-off)")

if __name__ == "__main__":
    report()