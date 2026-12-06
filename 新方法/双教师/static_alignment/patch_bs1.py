import re, os

def patch(path, old="batch_size = 2", new="batch_size = 1"):
    if not os.path.isfile(path):
        print("MISS", path); return False
    s = open(path, encoding="utf-8").read()
    if new in s and old not in s:
        print("already-bs1", path); return True
    if old in s:
        s = s.replace(old, new, 1)
        open(path, "w", encoding="utf-8").write(s)
        print("patched-bs1", path); return True
    print("pattern? ", path, " -> found='%s' in %r" % (old in s, [l for l in s.splitlines() if "batch_size" in l][:3]))
    return False

# source configs (affect future chains regis2-5)
patch("/duqifei/duqifei/fewshot/HOP3D/configs/scannet200/s0h_formal_regis1_scannet200_k5_aioff_20260819.py")
patch("/duqifei/duqifei/fewshot/HOP3D/configs/scannet200/s0hon_formal_regis1_scannet200_k5_20260819.py")
# live resume configs (read by train.sh -r true)
patch("/duqifei/duqifei/fewshot/HOP3D/exp/scannet200/s0h_formal_regis1_scannet200_k5_aioff_20260819/config.py")
patch("/duqifei/duqifei/fewshot/HOP3D/exp/scannet200/s0hon_formal_regis1_scannet200_k5_20260819/config.py")