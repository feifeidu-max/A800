"""Read only known owned GPU process memory counters and current GPU7 apps."""
import datetime
import json
import os
import subprocess
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
state=json.loads((root/'jobs/support_all_a1/state.json').read_text())
pid=state.get('child_pid')
r={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'known_stage':state.get('current'),
   'known_owned_container_pid':pid,'read_only':True}
if isinstance(pid,int):
    p=Path('/proc')/str(pid)
    r['owned_process_exists']=p.is_dir()
    if p.is_dir():
        r['uid']=p.stat().st_uid
        r['same_uid']=p.stat().st_uid==os.getuid()
        r['status']=[v for v in (p/'status').read_text().splitlines() if v.startswith(('Name:','State:','VmRSS:','Threads:'))]
        own_cuda={}
        if r['same_uid']:
            for v in (p/'environ').read_bytes().split(b'\0'):
                if v.startswith((b'CUDA_VISIBLE_DEVICES=',b'CUDA_DEVICE_ORDER=')):
                    key,value=v.decode().split('=',1);own_cuda[key]=value
        r['own_cuda']=own_cuda
for kind,command in (
    ('gpu', ['nvidia-smi','-i','7','--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free','--format=csv,noheader']),
    ('apps',['nvidia-smi','-i','7','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'])):
    cp=subprocess.run(command,capture_output=True,text=True,timeout=15)
    r[kind]={'rc':cp.returncode,'stdout':cp.stdout}
print(json.dumps(r,ensure_ascii=False,indent=2))
