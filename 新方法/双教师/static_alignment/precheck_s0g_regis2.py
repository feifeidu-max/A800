import os, subprocess, textwrap

# Pre-write the regis2 config exactly as run_formal_cell_generic.sh would, on the
# lightest path: just verify with python's Config.fromfile that the chain resolves.
cfg_path = "/duqifei/duqifei/fewshot/gfs-vl-official/configs/scannet200/s0g_formal_regis2_scannet200_k5_20260819.py"
body = '# auto-generated for check\n_base_ = ["s0g_formal_regis1_scannet200_k5_aioff_20260819.py"]\nregis_train_list = ["regis2"]\n'
open(cfg_path, "w").write(body)
print("written", cfg_path)

# Validate via Config.fromfile using the gfs-vl-official pointcept
test = textwrap.dedent('''
import sys
sys.path.insert(0, "/duqifei/duqifei/fewshot/gfs-vl-official")
from pointcept.utils.config import Config
c = Config.fromfile("/duqifei/duqifei/fewshot/gfs-vl-official/configs/scannet200/s0g_formal_regis2_scannet200_k5_20260819.py")
print("OK regis_train_list=", c.get("regis_train_list"))
print("OK epoch=", c.get("epoch"), "batch_size=", c.get("batch_size"))
''')
open("/tmp/cfg_check.py", "w").write(test)
r = subprocess.run(["python3", "/tmp/cfg_check.py"], capture_output=True, text=True)
print(r.stdout[-2000:])
print("ERR", r.stderr[-1200:] if r.returncode else "")