import subprocess, textwrap
test = textwrap.dedent('''
import sys
sys.path.insert(0, "/duqifei/duqifei/fewshot/gfs-vl-official")
from pointcept.utils.config import Config
c = Config.fromfile("/duqifei/duqifei/fewshot/gfs-vl-official/configs/scannet200/s0g_formal_regis2_scannet200_k5_20260819.py")
print("OK regis_train_list=", c.get("regis_train_list"))
print("OK epoch=", c.get("epoch"), "batch_size=", c.get("batch_size"))
''')
open("/tmp/cfg_check.py", "w").write(test)
py = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
r = subprocess.run([py, "/tmp/cfg_check.py"], capture_output=True, text=True, cwd="/duqifei/duqifei/fewshot/gfs-vl-official")
print("OUT:", r.stdout[-1500:])
print("ERR:", r.stderr[-1000:] if r.returncode else "")