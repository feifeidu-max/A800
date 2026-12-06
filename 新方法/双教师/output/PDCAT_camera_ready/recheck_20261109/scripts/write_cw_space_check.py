"""Write a compact JSON record of the class-weight label-space check."""
import ast
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "frozen_v2c_recalculation")
doc = json.load(open(os.path.join(RES, "frozen_v2c_all5.json"), encoding="utf-8"))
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


out = {"note": "cfg.class_weight is indexed by basefirst new_target ids; "
               "compare against w_bf (correct space) and w_bn (interleaved "
               "values placed in the same vector)", "folds": {}}
for fold, f in doc["folds"].items():
    cnt_bn = f["class_counts_bn"]
    cfg = f["cfg"]["class_weight_bf"]
    w_bn, w_bf, mean_novel = formula(cnt_bn)
    out["folds"][fold] = {
        "mean_novel": mean_novel,
        "max_abs_diff_bf": max(abs(cfg[i] - w_bf[i]) for i in range(57)),
        "max_abs_diff_bn": max(abs(cfg[i] - w_bn[i]) for i in range(57)),
        "exact_matches_bf": sum(abs(cfg[i] - w_bf[i]) < 1e-6 for i in range(57)),
        "exact_matches_bn": sum(abs(cfg[i] - w_bn[i]) < 1e-6 for i in range(57)),
        "cfg_is_byte_identical_to_regis2": (
            [round(x, 9) for x in cfg] ==
            [round(x, 9) for x in doc["folds"]["regis2"]["cfg"]["class_weight_bf"]]),
    }
with open(os.path.join(RES, "class_weight_space_check.json"), "w",
          encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
