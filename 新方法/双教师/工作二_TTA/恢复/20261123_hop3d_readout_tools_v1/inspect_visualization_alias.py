"""Inspect the visualizer dataset alias without loading data or executing source."""
import ast
import hashlib
import json
from pathlib import Path
root = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/repo')
r = {'query_gt_read': False, 'files': []}
for p in sorted((root/'pointcept/datasets').glob('*.py')):
    raw = p.read_bytes()
    text = raw.decode('utf-8')
    if 'ScanNet200Dataset_TEST_vis' not in text:
        continue
    tree = ast.parse(text)
    lines = text.splitlines()
    excerpts = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ('ScanNet200Dataset_TEST', 'ScanNet200Dataset_TEST_vis'):
            excerpts.append({'name': node.name, 'first_line': node.lineno,
                             'text': '\n'.join(lines[node.lineno-1:node.end_lineno])})
    r['files'].append({'path': str(p), 'sha256': hashlib.sha256(raw).hexdigest(), 'classes': excerpts})
print(json.dumps(r, ensure_ascii=False, indent=2))
