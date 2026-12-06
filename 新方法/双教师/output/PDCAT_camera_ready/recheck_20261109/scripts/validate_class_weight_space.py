"""Validate that cfg class_weight is the basefirst vector, not interleaved.

Recomputes gen_weight_v2c.py's registered formula from the per-class anchor
counts in frozen_v2c_all5.json and compares with cfg.class_weight_bf.
Read-only; no server access.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
doc = json.load(open(os.path.join(HERE, "..", "frozen_v2c_recalculation",
                                  "frozen_v2c_all5.json"), encoding="utf-8"))

for fold, f in doc["folds"].items():
    # bf->bn mapping from the per-class rows
    bf2bn = {}
    for p in f["per_class"]:
        bf2bn[p["bf"]] = p["bn"]
    if len(bf2bn) != 57:
        # classes absent from this fold have no row; fill from class-space later
        pass
    cnt_bn = [0] * 57
    for p in f["per_class"]:
        cnt_bn[p["bn"]] = p["count"]
    base_bn = {p["bn"] for p in f["per_class"] if p["kind"] == "base"}
    # Base names are exactly the 12 with kind=base; all should be present.
    w_bn = [1.0] * 57
    novel_raw = []
    for cid in range(57):
        if cid in base_bn:
            continue
        exp = max(int(cnt_bn[cid]) + 5000, 1)
        w_bn[cid] = 1.0 / math.sqrt(exp)
        novel_raw.append(w_bn[cid])
    mean_novel = sum(novel_raw) / len(novel_raw)
    for cid in range(57):
        if cid not in base_bn:
            w_bn[cid] = max(0.5, min(3.0, w_bn[cid] / mean_novel))
    # reconstruct bf vector from bf->bn; fall back to identity for missing
    w_bf_re = [1.0] * 57
    for bf in range(57):
        bn = bf2bn.get(bf)
        if bn is not None and bf >= 12:
            w_bf_re[bf] = w_bn[bn]
        elif bf >= 12:
            w_bf_re[bf] = float("nan")
    cfg_w = f["cfg"]["class_weight_bf"]
    diffs = [(i, cfg_w[i], w_bf_re[i]) for i in range(57)
             if not (abs(cfg_w[i] - w_bf_re[i]) < 1e-6)]
    print(fold, "max_abs_diff", max((abs(a - b) for _, a, b in diffs), default=0.0),
          "n_diff", len(diffs))
    if diffs[:5]:
        print("  first diffs", diffs[:5])
