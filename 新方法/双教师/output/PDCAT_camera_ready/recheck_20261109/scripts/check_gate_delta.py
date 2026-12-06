import json, os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                 "frozen_v2c_recalculation", "frozen_v2c_all5.json")
d = json.load(open(p, encoding="utf-8"))
for k, f in d["folds"].items():
    w = f["weights_raw"]
    print(k,
          "sum_product=%.6f" % w["sum_product"],
          "gate1=%.6f" % w["sum_product_gate1_allzero_fallback"],
          "delta=%.6f" % (w["sum_product_gate1_allzero_fallback"] - w["sum_product"]),
          "n_zero_conf=%d" % w["n_zero_conf_anchors"],
          "scenes_allzero=%d" % w["n_scenes_allzero_conf"],
          "anchors_in_allzero=%d" % w["n_anchor_in_allzero_scene"])
