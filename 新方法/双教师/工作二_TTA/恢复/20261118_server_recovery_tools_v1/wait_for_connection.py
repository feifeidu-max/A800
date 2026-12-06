"""Retry the authorized SSH endpoint at a low rate, without changing identities."""
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
root=Path(sys.argv[1])
if root.exists():raise RuntimeError('refuse existing connection check output')
root.mkdir(parents=True)
results=[]
for attempt in range(1,11):
    started=datetime.datetime.now().astimezone().isoformat()
    try:
        r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ConnectionAttempts=1',
            'a800','hostname'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=25)
        row={'attempt':attempt,'time':started,'returncode':r.returncode,
             'stdout':r.stdout.decode('utf-8',errors='replace').strip(),
             'stderr':r.stderr.decode('utf-8',errors='replace').strip()}
    except subprocess.TimeoutExpired:
        row={'attempt':attempt,'time':started,'status':'timeout'}
    results.append(row)
    (root/'progress.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(row,ensure_ascii=False),flush=True)
    if row.get('returncode')==0:
        (root/'complete.json').write_text(json.dumps({'status':'connected','attempts':results},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        raise SystemExit(0)
    if attempt<10:time.sleep(30)
(root/'complete.json').write_text(json.dumps({'status':'connection_still_unavailable','attempts':results},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
raise SystemExit(2)
