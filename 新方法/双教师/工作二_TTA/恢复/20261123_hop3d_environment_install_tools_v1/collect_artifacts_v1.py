"""Read-only collection of freeze/provenance/receipt text for local archiving."""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
paths = {
    'freeze': ROOT / 'reports/env_pip_freeze_20261123_v1_a3.txt',
    'final_receipt': ROOT / 'reports/env_final_receipt_20261123_v1_a3.json',
    'download_verify': ROOT / 'reports/env_download_20261123_v1_retry_a1_verify.json',
    'install_done': ROOT / 'reports/env_install_20261123_v1_a1_done.json',
    'sharedarray_done': ROOT / 'reports/env_install_sharedarray_20261123_v1_a2_done.json',
    'cpu_check_receipt': ROOT / 'reports/env_cpu_check_20261123_v1_a2.json',
}
out = {}
for key, p in paths.items():
    out[key] = {'path': str(p), 'exists': p.is_file(),
                'text': p.read_text(encoding='utf-8', errors='replace') if p.is_file() else None}
print(json.dumps(out, ensure_ascii=False))
