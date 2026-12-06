"""Read-only exact copy source for the a2 receipt (superseded, bytes preserved)."""
import hashlib
import json
from pathlib import Path

p = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/'
         'reports/env_final_receipt_20261123_v1_a2.json')
h = hashlib.sha256()
with open(p, 'rb') as f:
    for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
        h.update(chunk)
print(json.dumps({'path': str(p), 'bytes': p.stat().st_size,
                  'sha256': h.hexdigest(),
                  'text': p.read_text(encoding='utf-8', errors='replace')},
                 ensure_ascii=False))
