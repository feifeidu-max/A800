import json, os, sys
p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))
for fold, f in d["folds"].items():
    print("=" * 20, fold)
    print("integrity:", json.dumps(f["integrity"], ensure_ascii=False))
    w = f["weights_raw"]
    print("weights_raw:", json.dumps({k: w[k] for k in (
        "sum_wconf", "sum_wclass", "sum_product", "mean_wconf_per_anchor",
        "mean_wclass_per_anchor", "mean_product_per_anchor",
        "ratio_product_over_wclass", "ratio_product_over_wconf",
        "conf_min", "conf_max", "wconf_min", "wconf_max",
        "n_zero_conf_anchors", "n_scenes_allzero_conf")}, ensure_ascii=False))
    cb = f["cb13"]
    print("cb13:", json.dumps({k: cb[k] for k in (
        "count", "sum_wconf", "sum_wclass", "sum_product", "mean_product",
        "ratio_product_over_wclass", "share_anchor_count", "share_sum_product")},
        ensure_ascii=False))
    print("cb13 per class:")
    for p in cb["per_class"]:
        print("  %-6d %-24s n=%-7d mean_product=%.4f ratio=%.4f" % (
            p["bf"], p["name"], p["count"], p["mean_product"],
            p["ratio_product_over_wclass"]))
