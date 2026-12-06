"""Read-only collection of the download receipt with source URLs."""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
paths = {
    'download_done': ROOT / 'reports/env_download_20261123_v1_retry_a1_done.json',
    'download_progress': ROOT / 'reports/env_download_20261123_v1_retry_a1_progress.json',
    'download_launch': ROOT / 'reports/env_download_20261123_v1_retry_a1_launch.json',
    'install_launch': ROOT / 'reports/env_install_20261123_v1_a1_launch.json',
    'sharedarray_launch': ROOT / 'reports/env_install_sharedarray_20261123_v1_a2_launch.json',
}
out = {k: {'path': str(p), 'exists': p.is_file(),
           'text': p.read_text(encoding='utf-8', errors='replace') if p.is_file() else None}
       for k, p in paths.items()}
print(json.dumps(out, ensure_ascii=False))
