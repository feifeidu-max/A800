import io
p = "/duqifei/duqifei/fewshot/HOP3D/configs/scannet200/codex_smoke_phase2_entropy_256_k5_regis1_bs2.py"
s = open(p, encoding="utf-8").read()
old = "dict(type=\"SphereCrop\", point_max=102400, mode=\"random\")"
new = "dict(type=\"SphereCrop\", point_max=65536, mode=\"random\")"
n = s.count(old)
print("occurrences of train-random point_max=102400:", n)
if n >= 1:
    s = s.replace(old, new, 1)   # replace only the train one (first)
    open(p, "w", encoding="utf-8").write(s)
    print("patched train point_max -> 65536")
s2 = open(p, encoding="utf-8").read()
print("train uses 65536:", "point_max=65536, mode=\"random\"" in s2)
print("test-crop still 102400:", "mode=\"all\"), point_max=102400" in s2 or "point_max=102400, mode=\"all\"" in s2)