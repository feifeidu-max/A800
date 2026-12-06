"""Upload explicit trusted check/report helpers under fresh immutable remote names."""
import argparse
import base64
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

SERVER=r'''
import base64,hashlib,json,sys
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
payload=json.loads(sys.stdin.buffer.read())
rows=[]
for row in payload:
    relative=Path(row['relative'])
    assert not relative.is_absolute() and '..' not in relative.parts
    assert relative.parts[0] in ('control_v1','reports')
    p=root/relative
    assert not p.exists() and not p.is_symlink()
    raw=base64.b64decode(row['data'],validate=True)
    assert hashlib.sha256(raw).hexdigest()==row['sha256']
    rows.append((p,raw,row['sha256']))
for p,raw,digest in rows:
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write(raw)
print(json.dumps([{'path':str(p),'sha256':digest,'bytes':len(raw)} for p,raw,digest in rows],indent=2))
'''

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser()
    p.add_argument('--source',action='append',required=True)
    p.add_argument('--relative',action='append',required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if len(a.source)!=len(a.relative):raise ValueError('source/relative lengths differ')
    rows=[]
    for src,relative in zip(a.source,a.relative):
        raw=Path(src).read_bytes()
        rows.append({'relative':relative,'sha256':hashlib.sha256(raw).hexdigest(),
                     'data':base64.b64encode(raw).decode()})
    cp=subprocess.run(['ssh','-o','ConnectTimeout=20','a800','/usr/bin/python3 -I -B -c '+shlex.quote(SERVER)],
                      input=json.dumps(rows).encode(),capture_output=True,timeout=55)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    (out/'stdout.txt').write_bytes(cp.stdout);(out/'stderr.txt').write_bytes(cp.stderr)
    (out/'receipt.json').write_text(json.dumps({'returncode':cp.returncode,'count':len(rows)}),encoding='utf-8')
    print('uploaded',len(rows),'returncode',cp.returncode)
    return cp.returncode
if __name__=='__main__':raise SystemExit(main())
