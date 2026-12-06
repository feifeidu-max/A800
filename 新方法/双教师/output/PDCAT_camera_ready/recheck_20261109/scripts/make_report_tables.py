import json, os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                 "frozen_v2c_recalculation", "frozen_v2c_all5.json")
d = json.load(open(p, encoding="utf-8"))
folds = ["regis1", "regis2", "regis3", "regis4", "regis5"]
print("SUMMARY")
print("fold,n_anchor,n_points,sum_product,mean_product,sum_wclass,ratio,cb13_n,cb13_sumP,cb13_mean,cb13_ratio,cb13_share_n,cb13_share_P")
for k in folds:
    f = d["folds"][k]
    w, c, it = f["weights_raw"], f["cb13"], f["integrity"]
    print("%s,%d,%d,%.3f,%.6f,%.3f,%.6f,%d,%.3f,%.6f,%.6f,%.6f,%.6f" % (
        k, it["n_anchor"], it["n_points_scanned"], w["sum_product"],
        w["mean_product_per_anchor"], w["sum_wclass"],
        w["ratio_product_over_wclass"], c["count"], c["sum_product"],
        c["mean_product"], c["ratio_product_over_wclass"],
        c["share_anchor_count"], c["share_sum_product"]))
print()
print("CB13 COUNTS (bf id, name, " + ", ".join(folds) + ")")
names = d["cb13"]["names"]
bfs = d["cb13"]["basefirst_ids"]
for name, bf in zip(names, bfs):
    row = []
    for k in folds:
        f = d["folds"][k]
        row.append(str(f["class_counts_bf"][bf]))
    print("%d,%s,%s" % (bf, name, ",".join(row)))
print()
print("CB13 MEAN PRODUCT (bf id, name, " + ", ".join(folds) + ")")
for name, bf in zip(names, bfs):
    row = []
    for k in folds:
        f = d["folds"][k]
        hit = [p for p in f["cb13"]["per_class"] if p["bf"] == bf]
        row.append("%.4f" % hit[0]["mean_product"] if hit else "-")
    print("%d,%s,%s" % (bf, name, ",".join(row)))
