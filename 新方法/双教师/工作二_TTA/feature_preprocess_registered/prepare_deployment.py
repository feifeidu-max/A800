#!/usr/bin/env python3
"""Create a fresh manifest and bounded deployment inventory from reviewed snapshots."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {
    'common.py':'code_v1/common.py', 'select.py':'code_v1/select.py', 'full.py':'code_v1/full.py',
    'evaluate.py':'code_v1/evaluate.py', 'runtime.py':'code_v1/runtime.py',
    'test_common.py':'code_v1/test_common.py', 'test_select.py':'code_v1/test_select.py',
    'test_full.py':'code_v1/test_full.py', 'test_evaluate.py':'code_v1/test_evaluate.py',
    'dispatch.py':'code_dispatch_v1/dispatch.py', 'test_dispatch.py':'code_dispatch_v1/test_dispatch.py',
    'supervise.py':'supervision_v1/supervise.py'}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest = dict(schema_version=1, common_sha256=sha(HERE/'common.py'),
    select_worker_sha256=sha(HERE/'select.py'), full_worker_sha256=sha(HERE/'full.py'),
    evaluator_sha256=sha(HERE/'evaluate.py'), runtime_sha256=sha(HERE/'runtime.py'),
    dispatcher_sha256=sha(HERE/'dispatch.py'), supervisor_sha256=sha(HERE/'supervise.py'),
    protocol_sha256='bee39dff1942105462abc2fb1b6d83e036cd549d0a99948a0139fa52a39d72c8',
    ledger_sha256='e9f60a8d4f35e779b790a1ffb531c6c4873f6185aa7936495a1075f5c66096d0')
with (HERE/'code_manifest_v1.json').open('x', encoding='utf-8', newline='\n') as stream:
    json.dump(manifest, stream, indent=2); stream.write('\n')
FILES['code_manifest_v1.json'] = 'plans_v1/code_manifest_v1.json'
inventory = [dict(source=str(HERE/name), target=target, sha256=sha(HERE/name)) for name,target in FILES.items()]
with (HERE/'deploy_code_inventory_v1.json').open('x', encoding='utf-8', newline='\n') as stream:
    json.dump(inventory, stream, ensure_ascii=False, indent=2); stream.write('\n')
print(json.dumps(dict(manifest_sha256=sha(HERE/'code_manifest_v1.json'), files={x['target']:x['sha256'] for x in inventory}),indent=2))
