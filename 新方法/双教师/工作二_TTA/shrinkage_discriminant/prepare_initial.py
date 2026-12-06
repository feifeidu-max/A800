#!/usr/bin/env python3
"""Create the fresh protocol and binding-helper deployment list."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE.parent / '原始特征共享收缩判别_固定支持选择与开发验证协议_20261109.md'
EXPECTED = '48f294df6dcaf0bb51e99c22a9d529e83c793a6906aecdd64a9327f8445c8ce5'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
if sha(PROTOCOL) != EXPECTED:
    raise ValueError('frozen protocol changed')
items = [dict(source=str(PROTOCOL), target='protocol_v1.md', sha256=EXPECTED),
         dict(source=str(HERE / 'bind_stage.py'), target='plans_v1/bind_stage.py', sha256=sha(HERE / 'bind_stage.py'))]
with (HERE / 'deploy_initial_inventory.json').open('x', encoding='utf-8', newline='\n') as stream:
    json.dump(items, stream, ensure_ascii=False, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps(dict(files={item['target']: item['sha256'] for item in items}), indent=2))
