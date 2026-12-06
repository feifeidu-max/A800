"""Report surviving Python package metadata without importing CUDA code."""
import json
import subprocess
from pathlib import Path
base=Path('/chencen005/users/duqifei/envs/open3dis')
info={'python_probe':{},'packages':[],'caches':[]}
r=subprocess.run([str(base/'bin/python'),'-I','-B','-c','import sys,json;print(json.dumps({"version":sys.version,"prefix":sys.prefix}))'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
info['python_probe']={'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
for site in (base/'lib/python3.8/site-packages',):
    if site.is_dir():
        info['packages']=[p.name for p in site.iterdir() if p.name.endswith(('.dist-info','.egg-info'))]
for path in (base.parent,base/'conda-meta',Path('/chencen005/users/duqifei/.cache/pip'),Path('/chencen005/users/duqifei/wheels')):
    info['caches'].append({'path':str(path),'exists':path.exists(),'children':[p.name for p in path.iterdir()][:120] if path.is_dir() else []})
print(json.dumps(info,indent=2))
