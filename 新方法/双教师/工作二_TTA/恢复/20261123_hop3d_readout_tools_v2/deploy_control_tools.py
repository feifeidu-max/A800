"""Send trusted stage-control helper files into a new remote tools directory."""
import base64
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
base = Path(__file__).resolve().parent
files = []
for name in ('stage_launcher.py', 'prepare_stage_plan.py', 'probe_experiment_status.py'):
    raw = (base / name).read_bytes()
    files.append({'name': name, 'sha256': hashlib.sha256(raw).hexdigest(), 'data': base64.b64encode(raw).decode('ascii')})
server = r'''
import base64,hashlib,json,sys
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v2/control_v1')
assert not root.exists()
payload=json.loads(sys.stdin.buffer.read())
root.mkdir(exist_ok=False)
written=[]
for row in payload:
    assert Path(row['name']).name==row['name'] and row['name'].endswith('.py')
    raw=base64.b64decode(row['data'],validate=True)
    assert hashlib.sha256(raw).hexdigest()==row['sha256']
    dest=root/row['name']
    with dest.open('xb') as f:f.write(raw)
    written.append({'path':str(dest),'sha256':row['sha256']})
print(json.dumps(written,indent=2))
'''
out = base.parent / '20261123_hop3d_control_deployment_v2_a1'
out.mkdir(exist_ok=False)
with (out/'stdout.txt').open('xb') as stdout,(out/'stderr.txt').open('xb') as stderr:
    cp=subprocess.run(['ssh','-o','ConnectTimeout=20','a800','/usr/bin/python3 -I -B -c '+shlex.quote(server)],
                      input=json.dumps(files).encode(),stdout=stdout,stderr=stderr,timeout=55)
(out/'receipt.json').write_text(json.dumps({'returncode':cp.returncode,'files':len(files)}),encoding='utf-8')
print('returncode',cp.returncode)
raise SystemExit(cp.returncode)
