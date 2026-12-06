"""List trained-student modules imported before constructing the restored PT-v3 model."""
import json
from pathlib import Path
repo=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/repo')
rows={}
for rel in ('pointcept/models/default.py','pointcept/models/stratified_transformer/__init__.py',
            'pointcept/models/stratified_transformer/stratified_transformer_v1m1_origin.py',
            'pointcept/utils/config.py'):
    path=repo/rel
    if path.is_file():rows[rel]='\n'.join(line for line in path.read_text().splitlines() if 'import' in line)
print(json.dumps(rows,indent=2))
