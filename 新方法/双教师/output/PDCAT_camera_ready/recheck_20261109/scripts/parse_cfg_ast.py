#!/usr/bin/env python3
"""Safely extract literal top-level assignments from downloaded configs.

No config is imported or executed: only ast.parse + ast.literal_eval.
Read-only; writes a JSON summary next to this script.
"""
import ast
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DL = os.path.abspath(os.path.join(HERE, "..", "downloaded"))
OUT = os.path.join(HERE, "cfg_ast_extract.json")

KEYS = [
    "anchor_w_alpha", "anchor_w_tau", "noise_class_ids", "noise_weight",
    "class_weight", "dual_teacher_target_dir", "dual_teacher_manifest",
    "save_path", "w_ce", "w_ce_bg", "ps_thresh", "ai_thresh",
    "batch_size", "epoch", "seed",
]


def _literal(node):
    # Support dict({...}) as used by class_weight.
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id == "dict" and len(node.args) == 1 and not node.keywords:
        return _literal(node.args[0])
    return ast.literal_eval(node)


def extract(path):
    src = open(path, "r", encoding="utf-8", errors="strict").read()
    tree = ast.parse(src, filename=path)
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id in KEYS:
                try:
                    found[tgt.id] = _literal(node.value)
                except Exception as exc:
                    found[tgt.id] = {"__unparsed__": type(node.value).__name__,
                                     "__error__": str(exc)}
    # dataset kwargs live inside dict(...) calls; collect the last occurrence
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in (
                "dual_teacher_target_dir", "dual_teacher_manifest"):
            try:
                found[node.arg] = ast.literal_eval(node.value)
            except Exception:
                pass
    return {
        "path": os.path.abspath(path),
        "sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
        "size": len(src.encode("utf-8")),
        "assignments": found,
    }


def main():
    out = {}
    for i in range(1, 6):
        p = os.path.join(DL, f"cfg_regis{i}.py")
        out[f"regis{i}"] = extract(p)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: {"sha256": v["sha256"],
                          "target_dir": v["assignments"].get("dual_teacher_target_dir"),
                          "alpha": v["assignments"].get("anchor_w_alpha"),
                          "tau": v["assignments"].get("anchor_w_tau"),
                          "noise_weight": v["assignments"].get("noise_weight"),
                          "noise_ids": v["assignments"].get("noise_class_ids")}
                      for k, v in out.items()}, ensure_ascii=False, indent=1))
    # print class weights compactly for comparison
    cws = {k: v["assignments"].get("class_weight") for k, v in out.items()}
    base = cws["regis2"]
    for k, w in cws.items():
        if isinstance(w, dict):
            diffs = {kk: (base.get(kk), w.get(kk)) for kk in set(base) | set(w)
                     if base.get(kk) != w.get(kk)}
            print(k, "class_weight entries", len(w), "diff_vs_regis2", diffs)
    print("OUT", OUT)


if __name__ == "__main__":
    main()
