#!/usr/bin/env python3
"""Deploy the frozen fusion core and protocol to fresh remote paths only."""
import base64
import hashlib
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_dual_representation_20261108'
SPECS = (
    (HERE / 'operators.py', 'code_v1/operators.py', 'dafe5145874ba9a5eddcb1ee330e5b0d087eecdc68bb2bae32919e31bf5a7f00'),
    (HERE / 'test_operators.py', 'code_v1/test_operators.py', '63e1a4e8c647c91ae34436617fce4ba39e1bbf41c37834bee772ffc7015af429'),
    (HERE.parent / '固定双表示概率融合_支持选择与开发验证协议_20261108.md', 'protocol_v1.md',
     '37b10b669b9881b621f331f6f866c7f6183e8e99c49bd8738edd3c9843b25ae6'),
)


def main():
    files = []
    for source, relative, expected in SPECS:
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('local fixed source differs: ' + str(source))
        files.append((relative, expected, base64.b64encode(data).decode('ascii')))
    remote = '''import base64, hashlib, json
from pathlib import Path
root = Path(ROOT_VALUE)
assert not root.exists() and not root.is_symlink(), 'fresh experiment root required'
files = FILES_VALUE
for _, digest, encoded in files:
    assert hashlib.sha256(base64.b64decode(encoded)).hexdigest() == digest
root.mkdir()
(root / 'code_v1').mkdir()
for relative, digest, encoded in files:
    path = root / relative
    with path.open('xb') as stream:
        stream.write(base64.b64decode(encoded))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
print(json.dumps({'status': 'deployed', 'files': {relative: digest for relative, digest, _ in files}, 'automatic_launch': False}))
'''.replace('ROOT_VALUE', repr(ROOT)).replace('FILES_VALUE', repr(files))
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
                             '/usr/bin/python3.10 -I -B -'], input=remote, text=True,
                            encoding='utf-8', capture_output=True, timeout=45)
    print(result.stdout, end='')
    if result.stderr:
        print(result.stderr, end='')
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
