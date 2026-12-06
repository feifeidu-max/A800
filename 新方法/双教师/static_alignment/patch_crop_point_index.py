import io

path = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/pointcept/engines/novel_adapter_v3u_fusion_audit_trainer.py"
src = open(path, encoding="utf-8").read()
old = '"displacement",\n            "strength",\n        ):'
new = '"displacement",\n            "strength",\n            "point_index",\n        ):'
assert old in src, "pattern not found"
src = src.replace(old, new, 1)
open(path, "w", encoding="utf-8").write(src)
print("patched")

# verify
src2 = open(path, encoding="utf-8").read()
assert '"point_index",' in src2
print("point_index now in crop keys: OK")