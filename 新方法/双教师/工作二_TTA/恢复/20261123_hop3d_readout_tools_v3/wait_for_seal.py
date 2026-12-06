"""Wait read-only for one explicitly identified stage artifact, with bounded SSH retries."""
import argparse
import datetime
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

REMOTE=r'''
import json,sys
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
relative=sys.argv[1]
assert not Path(relative).is_absolute() and '..' not in Path(relative).parts
path=root/relative
r={'member':relative,'exists':path.is_file()}
if path.is_file():
    value=json.loads(path.read_text())
    r['status']=value.get('status')
    r['stage']=value.get('stage')
    r['key']=value.get('key')
else:
    progress=path.parent/'progress.json'
    terminal=path.parent/'terminal.json'
    if progress.is_file():r['progress']=json.loads(progress.read_text())
    if terminal.is_file():r['terminal']=json.loads(terminal.read_text())
print(json.dumps(r,ensure_ascii=False))
'''

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser()
    p.add_argument('--member',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--interval',type=int,default=60)
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    failures=0
    with (out/'events.jsonl').open('x',encoding='utf-8') as events:
        while True:
            try:
                cmd='/usr/bin/python3 -I -B -c '+shlex.quote(REMOTE)+' '+shlex.quote(a.member)
                cp=subprocess.run(['ssh','-o','ConnectTimeout=20','a800',cmd],capture_output=True,timeout=40)
                if cp.returncode:raise RuntimeError('remote returncode '+str(cp.returncode))
                value=json.loads(cp.stdout);failures=0
            except (subprocess.TimeoutExpired,ValueError,RuntimeError) as exc:
                failures+=1;value={'status':'connection_unavailable','failures':failures,'error':str(exc)}
            value['local_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
            events.write(json.dumps(value,ensure_ascii=False)+'\n');events.flush()
            print(json.dumps(value,ensure_ascii=False),flush=True)
            terminal=value.get('terminal',{})
            if value.get('exists') or terminal.get('status')=='failed' or failures>=10:
                (out/'terminal.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
                return 0 if value.get('exists') else 2 if failures>=10 else 1
            time.sleep(a.interval)
if __name__=='__main__':raise SystemExit(main())
