"""Fetch explicit small experiment receipts over ssh a800, with local hash checks."""
import argparse
import base64
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath
SERVER = r'''
import base64, hashlib, json, sys
from pathlib import Path
request=json.loads(sys.stdin.buffer.read())
root=Path(request['root'])
assert str(root) in ('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v1','/chencen005/users/duqifei/work2_hop3d_readout_20261123_v2','/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
rows=[]
for rel in request['members']:
    path=root/rel
    assert not Path(rel).is_absolute() and '..' not in Path(rel).parts
    assert path.is_file() and not path.is_symlink() and path.stat().st_size<=2000000
    raw=path.read_bytes()
    rows.append({'member':rel,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'data':base64.b64encode(raw).decode()})
print(json.dumps(rows))
'''

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser()
    p.add_argument('--version',choices=('v1','v2','v3'),default='v3')
    p.add_argument('--member',action='append',required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    root='/chencen005/users/duqifei/work2_hop3d_readout_20261123_'+a.version
    cp=subprocess.run(['ssh','-o','ConnectTimeout=20','a800','/usr/bin/python3 -I -B -c '+shlex.quote(SERVER)],
                      input=json.dumps({'root':root,'members':a.member}).encode(),capture_output=True,timeout=55)
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/'stderr.txt').write_bytes(cp.stderr)
    if cp.returncode:
        raise RuntimeError('remote artifact retrieval failed: '+str(cp.returncode))
    rows=json.loads(cp.stdout)
    index=[]
    for row in rows:
        raw=base64.b64decode(row.pop('data'),validate=True)
        if len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:
            raise ValueError('transport identity mismatch')
        relative=PurePosixPath(row['member'])
        dest=out.joinpath(*relative.parts)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as stream:stream.write(raw)
        index.append(row)
    (out/'index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(index,ensure_ascii=False,indent=2))
if __name__=='__main__':
    main()
