"""Read-only one-stage watcher; exits only on the registered batch terminal state."""
import argparse
import datetime
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

REMOTE = r'''
import json,sys
from pathlib import Path
job=Path(sys.argv[1])
root=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
assert job.parent==root/'jobs' and job.is_dir()
state=json.loads((job/'state.json').read_text()) if (job/'state.json').is_file() else {'status':'starting'}
result={'job':job.name,'status':state.get('status'),'completed':state.get('completed',0),'total':state.get('total'),
        'current':state.get('current'),'stage':state.get('stage'),'error':state.get('error')}
if state.get('current'):
    key=state['current'];stage=state.get('stage')
    candidates=sorted((root/'runs').glob(key+'_'+str(stage)+'_*'))
    for d in candidates:
        p=d/'progress.json'
        if p.is_file():result['progress']=json.loads(p.read_text())
if (job/'done.json').is_file():result['done']=json.loads((job/'done.json').read_text())
print(json.dumps(result,ensure_ascii=False))
'''

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser()
    p.add_argument('--job',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--interval',type=int,default=60)
    a=p.parse_args()
    job='/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3/jobs/'+a.job
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    failures=0
    with (out/'events.jsonl').open('x',encoding='utf-8') as events:
        while True:
            argv=['ssh','-o','ConnectTimeout=20','a800',
                  '/usr/bin/python3 -I -B -c '+shlex.quote(REMOTE)+' '+shlex.quote(job)]
            try:
                cp=subprocess.run(argv,capture_output=True,timeout=40)
                if cp.returncode!=0:raise RuntimeError('ssh returncode '+str(cp.returncode))
                value=json.loads(cp.stdout)
                failures=0
            except (subprocess.TimeoutExpired,RuntimeError,ValueError) as error:
                failures+=1
                value={'status':'connection_unavailable','consecutive_failures':failures,'error':str(error)}
            value['local_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
            events.write(json.dumps(value,ensure_ascii=False)+'\n');events.flush()
            print(json.dumps(value,ensure_ascii=False),flush=True)
            if value.get('done'):
                (out/'terminal.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
                return 0 if value['done']['status']=='complete' else 1
            if failures>=10:
                (out/'terminal.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
                return 2
            time.sleep(a.interval)
if __name__=='__main__':raise SystemExit(main())
