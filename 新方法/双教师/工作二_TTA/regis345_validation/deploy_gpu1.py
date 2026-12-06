#!/usr/bin/env python3
"""Deploy the new GPU1-only files to fresh paths without launching an experiment."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_regis345_validation_20261108'
SPECS = (
    ('gpu1_v1/cache_runtime.py', 'gpu1_runtime_v1/cache_runtime.py', '72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7'),
    ('gpu1_v1/check_device_runtime.py', 'gpu1_runtime_v1/check_device_runtime.py', '7f53edc21280fadaf025de0747d8bd5b36b7231de33a6fc08c944c5928728292'),
    ('gpu1_v1/build_support.py', 'gpu1_code_support_v1/build_support.py', '022dbf51db09d8a24a5137bd825a2b0a94c737a3eeebf607ae608b4f89b12bc5'),
    ('gpu1_v1/run.py', 'gpu1_code_v1/run.py', 'cb4b808eaa205b9f089e165ef24a0c6076937794af4a1258e2a08d14c21b58d0'),
    ('gpu1_v1/evaluate.py', 'gpu1_code_evaluate_v1/evaluate.py', 'da67622c96441e33065784c77e95aaf8f6e40a65edd8e1acc8e08a260de13c5a'),
    ('dispatch_gpu1.py', 'code_dispatch_gpu1_v1/dispatch_gpu1.py', 'e23b5e55e317d288226e72a71c364a4b5aa22b5d3fc945536ee4c9f690757529'),
    ('supervise_gpu1.py', 'supervision_gpu1_v1/supervise_gpu1.py', '7d947687e58cbb4a0d61d9c937be614d8355e2e3cae3b0360554f0007d9e2a39'),
    ('bind_phase_gpu1.py', 'plans_v1/bind_phase_gpu1.py', '6f8d2198fac63847dda5b627d7d400f23907f9659a2da2937fe6ea05d279d310'),
)


def main():
    payload = []
    for local, target, expected in SPECS:
        data = (HERE / local).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('local source SHA differs: ' + local)
        payload.append((target, expected, base64.b64encode(data).decode('ascii')))
    for path, target in (
        (HERE / 'gpu1_v1/check_hardware.py', 'gpu1_runtime_v1/check_hardware.py'),
        (HERE / 'regis5_code_manifest_gpu1_v1.json', 'plans_v1/regis5_code_manifest_gpu1_v1.json'),
        (HERE.parent / 'GPU1接入与双卡并行执行补充记录_20261108.md', 'gpu1_execution_addendum_v1.md'),
    ):
        data = path.read_bytes()
        payload.append((target, hashlib.sha256(data).hexdigest(), base64.b64encode(data).decode('ascii')))
    remote = '''import base64, hashlib, json
from pathlib import Path
root = Path(ROOT_VALUE)
files = PAYLOAD_VALUE
assert root.is_dir() and not root.is_symlink()
for relative, expected, encoded in files:
    target = root / relative
    assert not target.exists() and not target.is_symlink(), 'fresh target required: ' + relative
    assert target.parent == root or target.parent.parent == root
    if target.parent.exists():
        assert target.parent.is_dir() and not target.parent.is_symlink()
    assert hashlib.sha256(base64.b64decode(encoded)).hexdigest() == expected
for parent in sorted({str((root / relative).parent) for relative, _, _ in files}):
    path = Path(parent)
    if not path.exists():
        path.mkdir(exist_ok=False)
for relative, expected, encoded in files:
    target = root / relative
    with target.open('xb') as stream:
        stream.write(base64.b64decode(encoded))
    assert hashlib.sha256(target.read_bytes()).hexdigest() == expected
print(json.dumps({'status': 'deployed', 'files': {relative: expected for relative, expected, _ in files}, 'automatic_experiment_launch': False}))
'''.replace('ROOT_VALUE', repr(ROOT)).replace('PAYLOAD_VALUE', repr(payload))
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
                             '/usr/bin/python3.10 -I -B -'], input=remote,
                            text=True, encoding='utf-8', capture_output=True, timeout=45)
    print(result.stdout, end='')
    if result.stderr:
        print(result.stderr, end='')
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
