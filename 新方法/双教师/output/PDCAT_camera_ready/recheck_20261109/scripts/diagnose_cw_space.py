"""Determine whether each final cfg.class_weight is basefirst or interleaved.

Recomputes the registered A2 formula from the actual v2c bank counts:
  exp = count_bn + 5000; w = 1/sqrt(exp); mean-normalize over 45 novel;
  clip [0.5, 3]; base = 1; then w_bf[b] = w_bn[BF2BN[b]].
Compares cfg values against w_bf (correct space) and w_bn (interleaved-space
values placed in a basefirst-indexed vector).
"""
import ast
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
doc = json.load(open(os.path.join(ROOT, "frozen_v2c_recalculation",
                                  "frozen_v2c_all5.json"), encoding="utf-8"))
gsrc = open(os.path.join(ROOT, "downloaded", "gfs_class_space_v4.py"),
            encoding="utf-8").read()
tree = ast.parse(gsrc)
gfs = base = None
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 \
            and isinstance(node.targets[0], ast.Name):
        if node.targets[0].id == "GFS57_INTERLEAVED":
            gfs = ast.literal_eval(node.value)
        elif node.targets[0].id == "BASE_NAMES":
            base = ast.literal_eval(node.value)
novel = [n for n in gfs if n not in set(base)]
bf_names = base + novel
bf2bn = [gfs.index(n) for n in bf_names]
bn2bf = [0] * 57
for b, bn in enumerate(bf2bn):
    bn2bf[bn] = b


def formula(cnt_bn):
    base_bn = set(bf2bn[:12])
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
    w_bf = [1.0] * 57
    for b in range(12, 57):
        w_bf[b] = w_bn[bf2bn[b]]
    return w_bn, w_bf, mean_novel


for fold, f in doc["folds"].items():
    cnt_bn = f["class_counts_bn"]
    cfg = f["cfg"]["class_weight_bf"]
    w_bn, w_bf, mean_novel = formula(cnt_bn)
    d_bf = max(abs(cfg[i] - w_bf[i]) for i in range(57))
    d_bn = max(abs(cfg[i] - w_bn[i]) for i in range(57))
    print("=" * 20, fold, "mean_novel=%.6f" % mean_novel)
    print("  max|cfg-w_bf| = %.6f   (basefirst hypothesis)" % d_bf)
    print("  max|cfg-w_bn| = %.6f   (interleaved hypothesis)" % d_bn)
    # correlation-ish: count exact matches
    print("  exact matches: cfg==w_bf %d/57, cfg==w_bn %d/57" % (
        sum(abs(cfg[i] - w_bf[i]) < 1e-6 for i in range(57)),
        sum(abs(cfg[i] - w_bn[i]) < 1e-6 for i in range(57))))
    print("  %-6s %-24s %-24s %8s %10s %10s %10s %10s" % (
        "bf", "name", "bn_name", "count", "cfg[bf]", "w_bf[bf]", "w_bn[bf]", "w_bn[bn]"))
    for b in range(57):
        if f["class_counts_bf"][b] == 0:
            continue
        if b < 12:
            continue
        print("  %-6d %-24s %-24s %8d %10.6f %10.6f %10.6f %10.6f" % (
            b, bf_names[b], gfs[bf2bn[b]], f["class_counts_bf"][b],
            cfg[b], w_bf[b], w_bn[b], w_bn[bf2bn[b]]))
