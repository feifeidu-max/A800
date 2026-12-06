#!/usr/bin/env python3
"""Install explicitly hashed new experiment files without replacing existing targets."""
import argparse
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_dual_representation_20261108'
PARENTS = {'code_v1', 'code_evaluate_v1', 'code_dispatch_v1', 'supervision_v1', 'plans_v1'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', required=True)
    args = parser.parse_args()
    items = json.loads(Path(args.inventory).read_text(encoding='utf-8'))
    payload = []
    seen = set()
    for item in items:
        relative = PurePosixPath(item['target'])
        if len(relative.parts) != 2 or relative.parts[0] not in PARENTS or relative.name in ('', '.', '..'):
            raise ValueError('unexpected deployment target')
        if str(relative) in seen:
            raise ValueError('duplicate deployment target')
        seen.add(str(relative))
        data = Path(item['source']).read_bytes()
        expected = item['sha256']
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('local file differs from explicit expected SHA')
        payload.append((str(relative), expected, base64.b64encode(data).decode('ascii')))
    code = '''import base64, hashlib, json
from pathlib import Path
root = Path(ROOT_VALUE)
files = PAYLOAD_VALUE
assert root.is_dir() and not root.is_symlink()
for relative, expected, encoded in files:
    target = root / relative
    assert not target.exists() and not target.is_symlink(), 'fresh target required: ' + relative
    assert target.parent.parent == root
    if target.parent.exists():
        assert target.parent.is_dir() and not target.parent.is_symlink()
    assert hashlib.sha256(base64.b64decode(encoded)).hexdigest() == expected
for directory in sorted({str((root / relative).parent) for relative, _, _ in files}):
    target = Path(directory)
    if not target.exists():
        target.mkdir()
for relative, expected, encoded in files:
    target = root / relative
    with target.open('xb') as stream:
        stream.write(base64.b64decode(encoded))
    assert hashlib.sha256(target.read_bytes()).hexdigest() == expected
print(json.dumps({'status': 'deployed', 'files': {name: digest for name, digest, _ in files}, 'automatic_launch': False}))
'''.replace('ROOT_VALUE', repr(ROOT)).replace('PAYLOAD_VALUE', repr(payload))
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
                             '/usr/bin/python3.10 -I -B -'], input=code, text=True,
                            encoding='utf-8', capture_output=True, timeout=45)
    print(result.stdout, end='')
    if result.stderr:
        print(result.stderr, end='')
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
