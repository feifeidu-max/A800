import json, os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfg_ast_extract.json")
d = json.load(open(p, encoding="utf-8"))
for k, v in d.items():
    a = v["assignments"]
    print(k, a.get("dual_teacher_target_dir"))
    print("  manifest", a.get("dual_teacher_manifest"))
    print("  alpha/tau/noise", a.get("anchor_w_alpha"), a.get("anchor_w_tau"), a.get("noise_weight"))
    cw = a["class_weight"]
    print("  class_weight base 0..11:", [cw[str(i)] for i in range(12)])
    print("  min/max", min(cw.values()), max(cw.values()))
