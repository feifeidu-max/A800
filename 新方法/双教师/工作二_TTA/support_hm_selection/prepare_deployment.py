#!/usr/bin/env python3
"""Freeze the final reviewed code into a fresh manifest without launching work."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE.parent / '支持IoU_HM选择规则消融_固定协议_20261109.md'
EXPECTED = '8e2fef41a6a9139e906a2e3310a57b2b088492c99f44140c5a6f769db2c44bd7'
FILES = {'operators.py':'code_v1/operators.py', 'test_operators.py':'code_v1/test_operators.py',
         'run.py':'code_v1/run.py', 'test_run.py':'code_v1/test_run.py',
         'evaluate.py':'code_evaluate_v1/evaluate.py', 'test_evaluate.py':'code_evaluate_v1/test_evaluate.py',
         'dispatch.py':'code_dispatch_v1/dispatch.py', 'test_dispatch.py':'code_dispatch_v1/test_dispatch.py',
         'supervise.py':'supervision_v1/supervise.py'}
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
if sha(PROTOCOL) != EXPECTED:
    raise ValueError('frozen protocol changed')
manifest = dict(schema_version=1, core_sha256=sha(HERE/'operators.py'), worker_sha256=sha(HERE/'run.py'),
                evaluator_sha256=sha(HERE/'evaluate.py'), dispatcher_sha256=sha(HERE/'dispatch.py'),
                supervisor_sha256=sha(HERE/'supervise.py'), protocol_sha256=EXPECTED)
with (HERE/'code_manifest_v1.json').open('x',encoding='utf-8',newline='\n') as stream:
    json.dump(manifest,stream,indent=2); stream.write('\n')
FILES['code_manifest_v1.json'] = 'plans_v1/code_manifest_v1.json'
items = [dict(source=str(HERE/name),target=target,sha256=sha(HERE/name)) for name,target in FILES.items()
         if name not in ('operators.py','test_operators.py')]
with (HERE/'deploy_code_inventory_v1.json').open('x',encoding='utf-8',newline='\n') as stream:
    json.dump(items,stream,ensure_ascii=False,indent=2); stream.write('\n')
print(json.dumps(dict(manifest_sha256=sha(HERE/'code_manifest_v1.json'),files={x['target']:x['sha256'] for x in items}),indent=2))
