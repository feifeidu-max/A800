"""Start isolated recovery dependency installation with logs and a process group."""
import json
import os
import subprocess
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
script=root/'scripts/install_core_environment_v1.py'
body='''import json,os,subprocess,time
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
p=root/'envs/pointcept/bin/python'
env=os.environ.copy()
env.update(PIP_CACHE_DIR=str(root/'downloads/pip_cache'),TMPDIR=str(root/'downloads/tmp'),OMP_NUM_THREADS='4',MAX_JOBS='4',CUDA_VISIBLE_DEVICES='')
(root/'downloads/tmp').mkdir(parents=True,exist_ok=True)
commands=[
 [str(p),'-I','-B','-m','pip','install','--disable-pip-version-check','--timeout','60','--retries','3','--index-url','https://pypi.org/simple','numpy==1.24.3','scipy==1.10.1','packaging==23.2','ninja==1.11.1.3','wheel==0.44.0','setuptools==68.2.2'],
 [str(p),'-I','-B','-m','pip','install','--disable-pip-version-check','--timeout','90','--retries','3','--extra-index-url','https://download.pytorch.org/whl/cu118','torch==2.1.0+cu118','torchvision==0.16.0+cu118'],
 [str(p),'-I','-B','-m','pip','install','--disable-pip-version-check','--timeout','60','--retries','3','--index-url','https://pypi.org/simple','addict==2.4.0','yapf==0.40.2','einops==0.8.1','timm==1.0.27','scikit-learn==1.3.0','spconv-cu118==2.3.6','plyfile==1.0.3','tensorboardX==2.6.2.2','ftfy==6.1.1','regex==2024.4.16','termcolor==2.4.0','pyyaml==6.0.1','tqdm==4.66.4','h5py==3.10.0','sharedarray==3.2.4'],
 [str(p),'-I','-B','-m','pip','install','--disable-pip-version-check','--timeout','60','--retries','3','--no-index','--find-links','https://data.pyg.org/whl/torch-2.1.0+cu118.html','torch-scatter==2.1.2+pt21cu118'],
]
results=[]
for i,cmd in enumerate(commands):
 print('COMMAND',i,cmd,flush=True)
 started=time.time()
 result=subprocess.run(cmd,env=env)
 results.append(dict(index=i,returncode=result.returncode,seconds=time.time()-started))
 with (root/'reports/install_core_progress.json').open('w') as stream:json.dump(results,stream,indent=2)
 if result.returncode:
  with (root/'reports/install_core_done.json').open('x') as stream:json.dump(dict(status='failed',results=results),stream,indent=2)
  raise SystemExit(result.returncode)
with (root/'reports/install_core_done.json').open('x') as stream:json.dump(dict(status='complete',results=results),stream,indent=2)
'''
with script.open('x',encoding='utf-8') as stream:stream.write(body)
log=root/'logs/install_core_environment_v1.log'
with log.open('xb') as stream:
    p=subprocess.Popen(['/usr/bin/python3','-I','-B',str(script)],stdout=stream,stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,start_new_session=True,cwd=str(root))
record={'pid':p.pid,'process_group':p.pid,'script':str(script),'log':str(log),'status':'started'}
with (root/'reports/install_core_launch.json').open('x') as stream:json.dump(record,stream,indent=2)
print(json.dumps(record,indent=2))
