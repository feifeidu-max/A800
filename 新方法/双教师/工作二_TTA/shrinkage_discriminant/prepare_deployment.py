#!/usr/bin/env python3
"""Freeze the reviewed candidate code and deployment inventory without launching it."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE.parent / '原始特征共享收缩判别_固定支持选择与开发验证协议_20261109.md'
PROTOCOL_SHA = '48f294df6dcaf0bb51e99c22a9d529e83c793a6906aecdd64a9327f8445c8ce5'
FILES = {
    'operators.py': 'code_v1/operators.py', 'run.py': 'code_v1/run.py',
    'test_operators.py': 'code_v1/test_operators.py', 'test_run.py': 'code_v1/test_run.py',
    'evaluate.py': 'code_evaluate_v1/evaluate.py', 'test_evaluate.py': 'code_evaluate_v1/test_evaluate.py',
    'dispatch.py': 'code_dispatch_v1/dispatch.py', 'test_dispatch.py': 'code_dispatch_v1/test_dispatch.py',
    'supervise.py': 'supervision_v1/supervise.py'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if sha(PROTOCOL) != PROTOCOL_SHA:
    raise ValueError('frozen protocol changed')
manifest = dict(schema_version=1, core_sha256=sha(HERE / 'operators.py'),
                worker_sha256=sha(HERE / 'run.py'), evaluator_sha256=sha(HERE / 'evaluate.py'),
                dispatcher_sha256=sha(HERE / 'dispatch.py'), supervisor_sha256=sha(HERE / 'supervise.py'),
                protocol_sha256=PROTOCOL_SHA)
write(HERE / 'code_manifest_v1.json', manifest)
FILES['code_manifest_v1.json'] = 'plans_v1/code_manifest_v1.json'
inventory = [dict(source=str(HERE / name), target=target, sha256=sha(HERE / name)) for name, target in FILES.items()
             if name not in ('operators.py', 'test_operators.py')]
write(HERE / 'deploy_code_inventory_v1.json', inventory)
print(json.dumps(dict(manifest_sha256=sha(HERE / 'code_manifest_v1.json'),
                      files={item['target']: item['sha256'] for item in inventory}), indent=2))
