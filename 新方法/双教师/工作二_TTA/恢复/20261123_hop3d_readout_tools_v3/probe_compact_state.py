"""Compact read-only state of the active GPU7 experiment and sealed stages."""
import datetime
import json
import subprocess
from pathlib import Path
ROOT=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
r={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'active_jobs':[], 'finished_jobs':[], 'sealed_stage_counts':{}}
for job in sorted((ROOT/'jobs').iterdir()):
    p=job/'state.json'
    if not p.is_file():continue
    s=json.loads(p.read_text())
    if s['status'] in ('complete','failed'):
        r['finished_jobs'].append({'job':job.name,'status':s['status'],'completed':s.get('completed'),'total':s.get('total'),'error':s.get('error')})
        continue
    row={'job':job.name,**{k:s.get(k) for k in ('status','current','stage','completed','total','child_pid')}}
    for run in sorted((ROOT/'runs').glob(str(s.get('current'))+'_'+str(s.get('stage'))+'_*')):
        p=run/'progress.json'
        if p.is_file():row['progress']=json.loads(p.read_text())
    r['active_jobs'].append(row)
for p in sorted((ROOT/'runs').glob('*/seal.json')):
    v=json.loads(p.read_text())
    r['sealed_stage_counts'][v['stage']]=r['sealed_stage_counts'].get(v['stage'],0)+1
cp=subprocess.run(['nvidia-smi','-i','7','--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
r['gpu7']=cp.stdout.strip()
print(json.dumps(r,ensure_ascii=False,indent=2))
