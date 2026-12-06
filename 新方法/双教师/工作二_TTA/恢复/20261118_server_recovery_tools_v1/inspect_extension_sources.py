"""Inspect only required package extensions and module imports in the restored repo."""
import json
from pathlib import Path
repo=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/repo')
rows={}
for rel in ('pointcept/models/__init__.py','pointcept/datasets/__init__.py',
            'pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py',
            'libs/pointops/setup.py','libs/pointops2/setup.py','libs/pointgroup_ops/setup.py'):
    path=repo/rel
    if path.is_file():
        text=path.read_text(encoding='utf-8')
        if rel.endswith('__init__.py') or 'setup.py' in rel:rows[rel]=text[:11000]
        else:rows[rel]='\n'.join(line for line in text.splitlines() if 'import' in line or 'flash_attn' in line)
print(json.dumps(rows,ensure_ascii=False,indent=2))
