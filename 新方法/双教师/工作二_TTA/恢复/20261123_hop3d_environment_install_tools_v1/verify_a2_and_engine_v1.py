"""Read-only: a2 receipt hash (prove untouched) and engines import log text."""
import hashlib
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
a2 = ROOT / 'reports/env_final_receipt_20261123_v1_a2.json'
a3 = ROOT / 'reports/env_final_receipt_20261123_v1_a3.json'
eng = ROOT / 'logs/env_engine_import_check_20261123_v1_a1.log'
def info(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return {'path': str(p), 'bytes': p.stat().st_size, 'sha256': h.hexdigest(),
            'mtime_ns': p.stat().st_mtime_ns}
out = {'a2': info(a2), 'a3': info(a3),
       'engine_log': {'path': str(eng), 'bytes': eng.stat().st_size,
                      'text': eng.read_text(encoding='utf-8', errors='replace')}}
print(json.dumps(out, ensure_ascii=False))
