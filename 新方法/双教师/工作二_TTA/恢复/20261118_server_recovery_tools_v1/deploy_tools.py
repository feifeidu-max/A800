"""Deploy selected local recovery tools by exact bytes to the fresh recovery scripts directory."""
import argparse
import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
p=argparse.ArgumentParser()
p.add_argument('--out',required=True)
p.add_argument('scripts',nargs='+')
a=p.parse_args()
folder=Path(a.out)
if folder.exists():raise RuntimeError('refuse existing local output')
folder.mkdir(parents=True)
payload={}
for rawpath in a.scripts:
    path=Path(rawpath)
    data=path.read_bytes()
    payload[path.name]={'bytes':base64.b64encode(data).decode(),'sha256':hashlib.sha256(data).hexdigest()}
code='''import base64,hashlib,json
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/scripts')
payload=PAYLOAD
rows=[]
for name,item in payload.items():
 path=root/name
 data=base64.b64decode(item['bytes'],validate=True)
 if hashlib.sha256(data).hexdigest()!=item['sha256']:raise RuntimeError('transport bytes')
 if path.exists():
  if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise RuntimeError('refuse overwrite '+str(path))
 else:
  with path.open('xb') as stream:stream.write(data)
 rows.append(dict(path=str(path),sha256=item['sha256']))
print(json.dumps(rows,indent=2))
'''.replace('PAYLOAD',repr(payload))
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','a800','/usr/bin/python3 -I -B -'],input=code.encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60)
(folder/'stdout.txt').write_bytes(r.stdout)
(folder/'stderr.txt').write_bytes(r.stderr)
print(r.stdout.decode('utf-8',errors='replace'))
if r.stderr:print(r.stderr.decode('utf-8',errors='replace'),file=sys.stderr)
raise SystemExit(r.returncode)
