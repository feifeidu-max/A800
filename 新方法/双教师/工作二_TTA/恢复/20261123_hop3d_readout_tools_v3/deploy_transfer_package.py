"""Deploy a new local experiment package by an exclusive hashed stdin payload."""
import argparse
import base64
import datetime
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath

REMOTE = '/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3'
CONFIG_ROOT = '/chencen005/users/duqifei/work2_recovery_20261118_v1/repo/source_hop3d_20261123_v3'
SERVER = r'''
import base64, datetime, hashlib, json, sys
from pathlib import Path
p = json.loads(sys.stdin.buffer.read())
root = Path(p['remote_root'])
assert str(root) == '/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3'
assert not root.exists() and not root.is_symlink(), 'fresh experiment root required'
files = []
for row in p['files']:
    dest = Path(row['path'])
    assert dest.is_absolute() and '..' not in dest.parts
    assert str(dest).startswith(str(root) + '/') or str(dest).startswith('/chencen005/users/duqifei/work2_recovery_20261118_v1/repo/source_hop3d_20261123_v3/')
    assert not dest.exists() and not dest.is_symlink(), 'retained target: ' + str(dest)
    raw = base64.b64decode(row['data'], validate=True)
    assert hashlib.sha256(raw).hexdigest() == row['sha256']
    files.append((dest, raw, row['sha256']))
root.mkdir(parents=False, exist_ok=False)
written = []
for dest, raw, digest in files:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as stream: stream.write(raw)
    assert hashlib.sha256(dest.read_bytes()).hexdigest() == digest
    written.append({'path': str(dest), 'sha256': digest, 'bytes': len(raw)})
for name in ('runs','logs','reports','jobs'):
    (root/name).mkdir(exist_ok=True)
r = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'status':'complete', 'root':str(root),'files':written,'query_gt_read':False}
with (root/'reports/deployment_v1.json').open('x') as f: json.dump(r,f,ensure_ascii=False,indent=2)
print(json.dumps(r,ensure_ascii=False,indent=2))
'''

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser()
    p.add_argument('--package', required=True)
    p.add_argument('--configs', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    files = []
    for base, remote in ((Path(a.package), REMOTE), (Path(a.configs), CONFIG_ROOT)):
        if not base.is_dir():
            raise ValueError('missing package root')
        for src in sorted(base.rglob('*')):
            if not src.is_file() or '__pycache__' in src.parts or src.suffix == '.pyc':
                continue
            raw = src.read_bytes()
            files.append({'path': remote + '/' + src.relative_to(base).as_posix(),
                          'sha256': hashlib.sha256(raw).hexdigest(),
                          'data': base64.b64encode(raw).decode('ascii')})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    payload = json.dumps({'remote_root': REMOTE, 'files': files}, ensure_ascii=False).encode('utf-8')
    cmd = '/usr/bin/python3 -I -B -c ' + shlex.quote(SERVER)
    with (out/'stdout.txt').open('xb') as stdout, (out/'stderr.txt').open('xb') as stderr:
        cp = subprocess.run(['ssh','-o','ConnectTimeout=20','a800',cmd], input=payload,
                            stdout=stdout,stderr=stderr,timeout=120)
    receipt = {'returncode':cp.returncode,'file_count':len(files),'payload_sha256':hashlib.sha256(payload).hexdigest()}
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2))
    return cp.returncode
if __name__ == '__main__':
    raise SystemExit(main())
