#!/usr/bin/env python3
"""Prepare fresh helper scripts and protocol inventory for the HM ablation."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'shrinkage_discriminant'
OLD_ROOT = 'work2_shrinkage_discriminant_20261109'
NEW_ROOT = 'work2_support_hm_selection_20261109'
PROTOCOL = HERE.parent / '支持IoU_HM选择规则消融_固定协议_20261109.md'
PROTOCOL_SHA = '8e2fef41a6a9139e906a2e3310a57b2b088492c99f44140c5a6f769db2c44bd7'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
if sha(PROTOCOL) != PROTOCOL_SHA:
    raise ValueError('frozen protocol changed')
for name in ('deploy_files.py', 'bind_stage.py', 'fetch_stage.py', 'watch_stage.py', 'capture_command.py'):
    text = (OLD / name).read_text(encoding='utf-8').replace(OLD_ROOT, NEW_ROOT)
    with (HERE / name).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
items = [dict(source=str(PROTOCOL), target='protocol_v1.md', sha256=PROTOCOL_SHA),
         dict(source=str(HERE / 'bind_stage.py'), target='plans_v1/bind_stage.py', sha256=sha(HERE / 'bind_stage.py'))]
with (HERE / 'deploy_initial_inventory.json').open('x', encoding='utf-8', newline='\n') as stream:
    json.dump(items, stream, ensure_ascii=False, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps(dict(files={item['target']: item['sha256'] for item in items}, automatic_launch=False)))
