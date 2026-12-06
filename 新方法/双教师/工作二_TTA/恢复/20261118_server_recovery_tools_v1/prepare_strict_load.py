"""Prepare and launch a full CPU strict-load check for all twenty source students."""
import json
import os
import subprocess
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
script=root/'scripts/strict_load_students_v1.py'
body='''import gc,hashlib,json,os,sys,time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='4'
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
sys.path.insert(0,str(root/'repo'))
import torch
from pointcept.utils.config import Config
from pointcept.models import build_model
ledger=json.loads((root/'execution_v1/plans_v1/source_ledger.json').read_text())
torch.set_num_threads(4)
rows=[]
for key,entry in sorted(ledger['entries'].items()):
 started=time.time()
 cfg=Config.fromfile(entry['config_path'],import_custom_modules=False)
 torch.manual_seed(20261106)
 model=build_model(cfg.model)
 ckpt=torch.load(entry['checkpoint_path'],map_location='cpu')
 state={name[7:] if name.startswith('module.') else name:tensor for name,tensor in ckpt['state_dict'].items()}
 if len(state)!=len(ckpt['state_dict']):raise RuntimeError('duplicate state keys')
 result=model.load_state_dict(state,strict=True)
 if result.missing_keys or result.unexpected_keys:raise RuntimeError('strict load failed')
 model.requires_grad_(False);model.eval()
 rows.append(dict(key=key,tensors=len(model.state_dict()),parameters=sum(p.numel() for p in model.parameters()),strict=True,seconds=time.time()-started))
 print(json.dumps(rows[-1]),flush=True)
 with (root/'reports/strict_load_progress.json').open('w') as stream:json.dump(rows,stream,indent=2)
 del state,ckpt,model,cfg;gc.collect()
with (root/'reports/strict_load_students_complete.json').open('x') as stream:json.dump(dict(status='complete',students=rows,torch=torch.__version__,python=sys.version,cuda_visible=''),stream,indent=2)
'''
with script.open('x') as stream:stream.write(body)
print(json.dumps({'script':str(script),'status':'prepared_not_started'},indent=2))
