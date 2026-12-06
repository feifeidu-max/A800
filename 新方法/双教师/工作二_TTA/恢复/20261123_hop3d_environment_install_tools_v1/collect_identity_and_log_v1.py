"""Read-only collection of interpreter identity report and CPU check log."""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
paths = {
    'identity': ROOT / 'reports/env_interpreter_identity_20261123_v1_a1.json',
    'cpu_log': ROOT / 'logs/env_cpu_check_20261123_v1_a2.log',
}
out = {k: {'path': str(p), 'exists': p.is_file(), 'bytes': p.stat().st_size if p.is_file() else None,
           'text': p.read_text(encoding='utf-8', errors='replace') if p.is_file() else None}
       for k, p in paths.items()}
print(json.dumps(out, ensure_ascii=False))
