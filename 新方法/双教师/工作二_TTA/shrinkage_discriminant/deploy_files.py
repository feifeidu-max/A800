#!/usr/bin/env python3
"""Deploy explicitly hashed new preprocessing files without overwriting targets."""
import argparse
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_shrinkage_discriminant_20261109'
PARENTS = {'code_v1', 'code_evaluate_v1', 'code_dispatch_v1', 'supervision_v1', 'plans_v1'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', required=True)
    parser.add_argument('--initialize', action='store_true')
    args = parser.parse_args()
    items = json.loads(Path(args.inventory).read_text(encoding='utf-8'))
    files, seen = [], set()
    for item in items:
        relative = PurePosixPath(item['target'])
        valid = (str(relative) == 'protocol_v1.md' or
                 (len(relative.parts) == 2 and relative.parts[0] in PARENTS
                  and relative.name not in ('', '.', '..')))
        if not valid or str(relative) in seen:
            raise ValueError('unexpected or duplicate deployment target')
        seen.add(str(relative))
        data = Path(item['source']).read_bytes()
        expected = item['sha256']
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('local source differs from explicit expected SHA')
        files.append((str(relative), expected, base64.b64encode(data).decode('ascii')))
    code = '''import base64, hashlib, json
from pathlib import Path
root = Path(ROOT_VALUE)
initialize = INITIALIZE_VALUE
files = FILES_VALUE
if initialize:
    assert not root.exists() and not root.is_symlink(), 'fresh root required'
else:
    assert root.is_dir() and not root.is_symlink(), 'existing experiment root required'
for relative, expected, encoded in files:
    target = root / relative
    assert not target.exists() and not target.is_symlink(), 'fresh target required: ' + relative
    assert hashlib.sha256(base64.b64decode(encoded)).hexdigest() == expected
if initialize:
    root.mkdir()
    for name in ('runs', 'jobs', 'logs', 'plans_v1'):
        (root / name).mkdir()
for relative, expected, encoded in files:
    target = root / relative
    if not target.parent.exists():
        target.parent.mkdir()
    assert not target.parent.is_symlink() and target.parent.is_dir()
    with target.open('xb') as stream:
        stream.write(base64.b64decode(encoded))
    assert hashlib.sha256(target.read_bytes()).hexdigest() == expected
print(json.dumps({'status': 'deployed', 'files': {r: d for r, d, _ in files}, 'automatic_launch': False}))
'''.replace('ROOT_VALUE', repr(ROOT)).replace('INITIALIZE_VALUE', repr(args.initialize)).replace('FILES_VALUE', repr(files))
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
