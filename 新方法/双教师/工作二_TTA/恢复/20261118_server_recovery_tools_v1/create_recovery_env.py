"""Create an isolated Python3.8 recovery environment without modifying survivors."""
import json
import subprocess
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
base=Path('/chencen005/users/duqifei/envs/open3dis/bin/python')
env=root/'envs/pointcept'
if env.exists():raise RuntimeError('refuse existing environment')
env.parent.mkdir(parents=True,exist_ok=True)
r=subprocess.run([str(base),'-I','-B','-m','venv','--copies',str(env)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
if r.returncode:raise RuntimeError(r.stderr)
old=Path('/duqifei/duqifei/.conda/envs/pointcept')
if old.exists() or old.is_symlink():raise RuntimeError('refuse existing old environment path')
old.parent.mkdir(parents=True,exist_ok=True)
old.symlink_to(env,target_is_directory=True)
probe=subprocess.run([str(old/'bin/python'),'-I','-B','-c','import sys,json;print(json.dumps({"python":sys.version,"prefix":sys.prefix,"executable":sys.executable}))'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
print(json.dumps({'status':'empty_venv_created','environment':str(env),'compatibility_path':str(old),
                 'probe_rc':probe.returncode,'probe_stdout':probe.stdout,'probe_stderr':probe.stderr},indent=2))
