# Align S0-H / S0-H-on base configs to point_max=65536 (train random crop only)
import io
paths = [
 "/duqifei/duqifei/fewshot/HOP3D/configs/scannet200/s0h_formal_regis1_scannet200_k5_aioff_20260819.py",
 "/duqifei/duqifei/fewshot/HOP3D/configs/scannet200/s0hon_formal_regis1_scannet200_k5_20260819.py",
]
old = "dict(type=\"SphereCrop\", point_max=102400, mode=\"random\")"
new = "dict(type=\"SphereCrop\", point_max=65536, mode=\"random\")"
for p in paths:
    s = open(p, encoding="utf-8").read()
    if old in s:
        s = s.replace(old, new)
        open(p, "w", encoding="utf-8").write(s)
        print("patched", p)
    elif new in s:
        print("already", p)
    else:
        print("PATTERN NOT FOUND", p)
        print([l for l in s.splitlines() if "SphereCrop" in l][:3])