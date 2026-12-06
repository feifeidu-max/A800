#!/usr/bin/env python3
import glob
import json

paths = glob.glob("/duqifei/duqifei/fewshot/logs/eval_v3an_v3j_budgeted_cw_full5/*.diag.json")
if not paths:
    paths = glob.glob("/duqifei/duqifei/fewshot/logs/offline_router_analysis/label_free_router_diag_lowquery_even_b12/*seed20260529*.json")
print(paths[:1])
diag = json.load(open(paths[0], encoding="utf-8"))
print("keys", sorted(diag.keys()))
print("support_summary", diag.get("support_summary", {}))
print("val_logit_summary", diag.get("val_logit_summary", {}))
rows = diag.get("class_rows", [])
print("class_row_keys", sorted(rows[0].keys()) if rows else [])
print("class_row0", rows[0] if rows else {})
