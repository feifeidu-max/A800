"""Read-only download status poll. Usage: status_download_v1.py <tag>"""
import json
import sys
from pathlib import Path

TAG = sys.argv[1] if len(sys.argv) > 1 else 'retry_a1'
ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
out = {}
for suffix in ('launch.json', 'progress.json', 'done.json'):
    name = 'env_download_20261123_v1_' + TAG + '_' + suffix
    p = ROOT / 'reports' / name
    out[name] = json.loads(p.read_text()) if p.is_file() else None

launch = out['env_download_20261123_v1_' + TAG + '_launch.json']
pid = launch.get('pid') if launch else None
proc = {}
if pid:
    p = Path('/proc/%d' % pid)
    proc['alive'] = p.is_dir()
    if proc['alive']:
        proc['comm'] = (p / 'comm').read_text().strip()
        proc['status_state'] = [l for l in (p / 'status').read_text().splitlines()
                                if l.startswith(('State:', 'PPid:', 'Threads:'))]
out['process'] = proc

dest = ROOT / ('downloads/hop3d_env_20261123_v1_' + TAG)
files = []
if dest.is_dir():
    for p in sorted(dest.iterdir()):
        files.append({'name': p.name, 'bytes': p.stat().st_size})
out['dest_files'] = files

log = ROOT / ('logs/env_download_20261123_v1_' + TAG + '.log')
if log.is_file():
    lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
    out['log_tail'] = lines[-15:]
print(json.dumps(out, ensure_ascii=False, indent=2))
